"""Durable local application service shared by HTTP and command-line adapters."""

from __future__ import annotations

import base64
import hashlib
import importlib.machinery
import importlib.util
import itertools
import json
import math
import os
import re
import shutil
import socket
import sqlite3
import stat
import statistics
import sys
import tempfile
import threading
import uuid
from collections import OrderedDict
from collections.abc import Callable, Iterable, Iterator, Mapping
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, NamedTuple, NoReturn, cast
from urllib.parse import urlparse

import yaml  # type: ignore[import-untyped]
from pydantic import BaseModel, Field, ValidationError, model_validator

from genesis import __version__
from genesis.analysis import AnalysisEngine, AnalysisExporter, OutcomePlan
from genesis.assistant import StudyAssistant
from genesis.checklists import CHECKLIST_ITEMS, checklist_record, persist_checklist
from genesis.compiler import (
    RETIRED_KEYS,
    UNREAD_KEYS,
    StudyCompiler,
    carry_unread,
    drop_legacy_defaults,
    drop_unread,
)
from genesis.elicitation import (
    AssistantEvaluation,
    ElicitationAssistant,
    ElicitationEngine,
    ElicitationSessionStore,
    PatchPreviewService,
    WorkflowRegistry,
    apply_operations,
    attribute_specification_error,
    code_digest,
    code_file_name,
    completion_checks,
    covers_operation,
    guided_needs_study_code_issues,
    is_code_path,
    render_declared_theory_inputs,
    require_completion_rules,
    stage_declaration_issues,
    stage_scoped_issues,
    validate_protected_paths,
    validate_reply_contract,
)
from genesis.elicitation import (
    SpecificationPatch as ElicitationSpecificationPatch,
)
from genesis.elicitation import (
    SpecificationPatchOperation as ElicitationPatchOperation,
)
from genesis.errors import NotFoundError
from genesis.evidence import (
    ExportMode,
    _is_contained_relative,
    evaluate_capabilities,
    publish_bundle,
    refuse_bundle_links,
    stage_bundle,
    verify_bundle_manifest_and_size,
    write_bundle_manifest,
)
from genesis.execution_manifest import (
    canonical_json,
    executor_code_digest,
    executor_code_reference,
    has_symlink,
    resolve_execution_manifest,
    scientific_config_digest,
)
from genesis.extensions import ExtensionManifest, ExtensionRegistry
from genesis.intent_check import SYSTEM as INTENT_SYSTEM
from genesis.intent_check import (
    assemble_intent_request,
    blocking_findings,
    parse_intent_findings,
)
from genesis.measurement import produced_refs
from genesis.outcome_plan import (
    _INCOMPLETE_ROUND,
    _observation_key,
    _value_repeats_row,
    check_dataset_id,
    compile_outcome_plan,
    materialize_datasets,
    outcome_plan_digest,
)
from genesis.persistence import (
    ObjectRef,
    PersistenceCoordinator,
    _redact_raw_responses,
    retention_purges,
)
from genesis.provider_errors import _own_words
from genesis.providers import (
    DEFAULT_MAX_RETRIES,
    AnswerPoolProvider,
    OpenAICompatibleProvider,
    ProviderExecutor,
    ProviderRequest,
    key_is_printable_ascii,
)
from genesis.readback import BUILD_PARTS, assemble_readback_request, readback_record
from genesis.readback import SYSTEM as READBACK_SYSTEM
from genesis.replay import ReplayMode
from genesis.runtime import _ID as _RUN_ID_SEGMENT
from genesis.runtime import (
    SEED_SCHEME_PER_ACTOR,
    SEED_SCHEME_PER_ROUND_ATTEMPT,
    SEED_SCHEMES,
    STATE_VALUE_TYPES,
    ArtifactStore,
    CallableExecutor,
    ContextEngine,
    DeterministicExecutor,
    ExecutorRegistry,
    OperationsExecutor,
    ProcessInvocation,
    ProcessResult,
    RecordedArtifactExecutor,
    RuleExecutor,
    RunController,
    Scheduler,
    StateStore,
    StateTransitionExecutor,
    StochasticExecutor,
    _attempt_limit_for,
    _invocation_id_for,
    _plain,
    derive_seed,
    expand_actor_instances,
    expand_protocol_conditions,
)
from genesis.schema_validation import (
    PackageSchemaCatalog,
    SchemaDiagnostic,
    SchemaValidationError,
)
from genesis.specification.models import SUPPORTED_MODEL_PROVIDERS, StrictModel
from genesis.tracing import DEFAULT_DEPTH, DEFAULT_MAX_STEPS, build_chain, resolve_seed

# One declared vocabulary, shared with the compiler's validation.
_STATE_TYPES = STATE_VALUE_TYPES

# At 2026-11-21T13:07:22Z the seed derivation changed. A manifest written before
# seed schemes were recorded carries no ``seed_scheme``, so its own
# ``generated_at`` says which code drew its seeds. Compared as a parsed UTC time,
# never as a string.
SEED_SCHEME_CUTOFF = datetime(2026, 11, 21, 13, 7, 22, tzinfo=UTC)

# The ``failed_by`` kind a full replay child records when the comparison of its
# result is ``mismatched``. It is a separate kind from ``run_error``: the child
# ran to the end, and what failed is the reproduction (Issue #339).
_REPLAY_RESULT_MISMATCH = "replay_result_mismatch"


class _ElicitationOutputFailure(ValueError):
    """Typed failure carrying safe diagnostics for bounded model-output repair."""

    def __init__(self, message: str, attempts: list[dict[str, Any]]) -> None:
        super().__init__(message)
        self.attempts = [dict(item) for item in attempts]


class SpecificationPatchOperation(StrictModel):
    """One deterministic, typed patch operation (AW-02).

    Paths address specification or checklist sections; only ``set`` operations
    are supported so every patch step is a full-value assignment.
    """

    path: str
    op: Literal["set"]
    value: Any = None
    evidence: list[dict[str, Any]] = Field(default_factory=list)


class SpecificationPatch(StrictModel):
    """Typed assistant-change envelope with evidence and review metadata."""

    operations: list[SpecificationPatchOperation]
    evidence: list[dict[str, Any]] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)
    unresolved_questions: list[str] = Field(default_factory=list)
    affected_checklist_items: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _check_shape(self) -> SpecificationPatch:
        if not self.operations:
            raise ValueError("PATCH_EMPTY: a patch must carry at least one operation")
        for operation in self.operations:
            if not operation.path.startswith("specification") and not operation.path.startswith(
                "checklist"
            ):
                raise ValueError(f"PATCH_PATH: unsupported patch path '{operation.path}'")
        return self

    def validate_deterministic(self) -> None:
        """Deterministic validation of the envelope shape (AW-02)."""
        if not self.operations:
            raise ValueError("PATCH_EMPTY: a patch must carry at least one operation")
        for operation in self.operations:
            if not operation.path.startswith("specification") and not operation.path.startswith(
                "checklist"
            ):
                raise ValueError(f"PATCH_PATH: unsupported patch path '{operation.path}'")


# Internal marker on a legacy derived row naming the event it was derived from.
_DERIVED_FROM = "__derived_from_event__"
_PACKAGE_SECTIONS = ("study", "openness", "theory", "domain", "protocol", "outcomes", "models")
# `code/` is carried like the other asset directories: import preserves every
# regular file, and the closure decides which of them a build carries.
_PACKAGE_ASSET_DIRS = ("prompts", "schemas", "data", "extensions", "code")
_FORM_FIELDS: frozenset[str] = frozenset(
    {
        "id",
        "title",
        "description",
        "owners",
        "source_citations",
        "artifact_refs",
        "package_compatibility",
        "origin",
        "approval",
        "extensions",
        "processes",
        "models",
        "artifacts",
        "prompts",
        "schemas",
        "research_question",
        "theory",
        "domain",
        "protocol",
        "theory_family",
        "constructs",
        "process_mappings",
        "relations",
        "feedback",
        "delays",
        "observables",
        "actors",
        "attributes",
        "states",
        "mechanisms",
        "institutions",
        "initialization",
        "visibility",
        "availability",
        "updates",
        "persistence",
        "time_model",
        "termination",
        "conditions",
        "factors",
        "matching",
        "random_streams",
        "outcomes",
        "datasets",
        "traces",
    }
)

_THEORY_BLOCK_FIELDS = frozenset(
    {
        "theory_family",
        "constructs",
        "process_mappings",
        "relations",
        "feedback",
        "delays",
        "observables",
    }
)
_DOMAIN_BLOCK_FIELDS = frozenset(
    {
        "actors",
        "attributes",
        "states",
        "artifacts",
        "mechanisms",
        "institutions",
        "initialization",
        "visibility",
        "availability",
        "updates",
        "persistence",
    }
)
_PROTOCOL_BLOCK_FIELDS = frozenset(
    {
        "time_model",
        "termination",
        "conditions",
        "factors",
        "matching",
        "random_streams",
    }
)


def _file_digest(path: Path, *, chunk: int = 1 << 20) -> str:
    """sha256 of a file read in bounded chunks (STH-003)."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(chunk):
            digest.update(block)
    return digest.hexdigest()


def _parquet_safe(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Project rows to parquet-writable scalars (nested values as JSON strings)."""
    safe = []
    for row in rows:
        item: dict[str, Any] = {}
        for key, value in row.items():
            if isinstance(value, (dict, list, tuple)):
                item[key] = json.dumps(value, default=str, sort_keys=True)
            else:
                item[key] = value
        safe.append(item)
    return safe


def _artifact_row(
    artifact: Mapping[str, Any],
    run_id: str,
    run: Mapping[str, Any],
    declared_ids: set[str],
) -> dict[str, Any] | None:
    """One artifact as an analysis row, or None if its payload is not an object."""
    payload = artifact["payload"]
    if not isinstance(payload, dict):
        return None
    row: dict[str, Any] = {
        "artifact_id": artifact["artifact_id"],
        "run_id": run_id,
        "time": 0,
        "condition_id": run.get("condition_id", "base"),
        "replication": int(run.get("replication", 1)),
    }
    row.setdefault("invocation_id", payload.get("invocation_id"))
    row.setdefault("process_id", payload.get("process_id"))
    row.setdefault("phase", payload.get("phase"))
    # Synthetic trace rows defer to the declared row for declared keys.
    row.update(
        {key: value for key, value in payload.get("outputs", {}).items() if key not in declared_ids}
    )
    if "value" in payload:
        original = payload["value"]
        declared = payload.get("declared_artifact_id")
        # The artifacts relation is counted on `value`. A record is spread, and
        # an inner field of that name wins; the whole record is not also written
        # onto the declared artifact id.
        row["value"] = original
        if isinstance(original, dict):
            row.update(original)
        elif isinstance(declared, str) and declared and declared != "value" and declared not in row:
            row[declared] = original
    return row


# Columns the engine writes on every dataset row, so rows from any cell stack.
CELL_COLUMNS = ("run_id", "experiment_id", "condition_id", "replication")


def _table_order(row: Mapping[str, Any]) -> tuple[str, float]:
    """Sort key for an analysis table: run, then round; stable within a round."""
    phase = row.get("phase")
    numeric = (
        float(phase) if isinstance(phase, int | float) and not isinstance(phase, bool) else math.inf
    )
    return (str(row.get("run_id", "")), numeric)


def _dataset_origin(source: Mapping[str, Any], build_path: Path) -> dict[str, Any]:
    """Where a dataset's values came from: the processes behind it, by kind.

    Read from the build's own files, so the label says what the declaration
    makes possible, not what a particular run happened to do.
    """

    def read(name: str) -> Any:
        path = build_path / name
        return json.loads(path.read_text()) if path.is_file() else None

    processes = read("processes.json")
    if not isinstance(processes, list):
        return {"label": "unknown", "sources": []}
    profiles = {
        str(item.get("id")): item
        for item in read("model_profiles.json") or []
        if isinstance(item, dict)
    }
    declared = [
        str(item.get("id")) for item in read("state_model.json") or [] if isinstance(item, dict)
    ]
    init = read("initialization.json")
    init = init if isinstance(init, dict) else {}

    def of(process: Mapping[str, Any]) -> dict[str, Any]:
        executor = process.get("executor")
        executor = executor if isinstance(executor, Mapping) else {}
        mode = executor.get("mode")
        if mode in {"generative", "semantic-evaluator"}:
            profile = profiles.get(str(executor.get("model_profile")), {})
            return {
                "kind": "model-generated",
                "process": process.get("id"),
                "model": profile.get("model"),
            }
        kind = "recorded" if mode == "recorded_artifact" else "engine-computed"
        return {"kind": kind, "process": process.get("id")}

    def writes(process: Mapping[str, Any]) -> set[str]:
        return {
            str(effect.get("field") if isinstance(effect, Mapping) else effect)
            for effect in process.get("state_effects") or []
        }

    kind = str(source.get("kind", ""))
    sources: list[dict[str, Any]] = []
    if kind == "artifacts":
        wanted = str(source.get("artifact_type"))
        sources = [of(p) for p in processes if wanted in produced_refs(p)]
    elif kind == "events":
        sources = [{"kind": "engine-computed"}]
    elif kind == "state":
        field = source.get("state")
        started = {
            "kind": str(init.get("origin") or "imported"),
            "data_source": init.get("data_source"),
        }
        init_field = init.get("state_field")
        if field is None:
            sources = [started] if init_field else []
            if any(name != init_field for name in declared):
                sources.append({"kind": "researcher-supplied"})
            sources += [of(p) for p in processes if writes(p)]
        else:
            if init_field == field:
                sources.append(started)
            elif field in declared:
                sources.append({"kind": "researcher-supplied"})
            sources += [of(p) for p in processes if field in writes(p)]
    sources = [item for index, item in enumerate(sources) if item not in sources[:index]]
    kinds = {item["kind"] for item in sources}
    if not kinds:
        return {"label": "unknown", "sources": []}
    return {"label": kinds.pop() if len(kinds) == 1 else "mixed", "sources": sources}


class _RunLease:
    """A run's execution lease, renewed on a background thread while it runs."""

    def __init__(
        self, persistence: PersistenceCoordinator, run_id: str, owner: str, ttl: float
    ) -> None:
        self.persistence, self.run_id, self.owner, self.ttl = persistence, run_id, owner, ttl
        self.lost = threading.Event()
        self._stopped = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        self.persistence.acquire_run_lease(self.run_id, self.owner, self.ttl)
        self._thread = threading.Thread(
            target=self._renew, name=f"genesis-lease-{self.run_id}", daemon=True
        )
        self._thread.start()

    def _renew(self) -> None:
        while not self._stopped.wait(self.ttl / 4):
            try:
                if not self.persistence.renew_run_lease(self.run_id, self.owner, self.ttl):
                    self.lost.set()
                    return
            except Exception:  # noqa: BLE001 - a missed renewal is retried next tick
                continue

    def stop(self) -> None:
        self._stopped.set()
        if self._thread is not None:
            self._thread.join(timeout=5)
        try:
            self.persistence.release_run_lease(self.run_id, self.owner)
        except Exception:  # noqa: BLE001 - an unreleased lease expires on its own
            pass


def _cell_columns(run_id: str, run: Mapping[str, Any]) -> dict[str, Any]:
    """Which run and cell a dataset row came from, as flat columns.

    Every exported row names its run, condition, replication and each factor
    level (``factor_<id>``), written by the engine: the cell was recorded only in
    the run manifest, so rows from different cells could not be stacked.
    """
    raw_condition = run.get("condition")
    condition: Mapping[str, Any] = raw_condition if isinstance(raw_condition, Mapping) else {}
    raw_factors = condition.get("factors")
    factors: Mapping[str, Any] = raw_factors if isinstance(raw_factors, Mapping) else {}
    columns: dict[str, Any] = {
        "run_id": run_id,
        "experiment_id": run.get("experiment_id"),
        "condition_id": run.get("condition_id", condition.get("id", "base")),
        "replication": int(run.get("replication", 1)),
    }
    columns.update({f"factor_{name}": level for name, level in sorted(factors.items())})
    return columns


def _source_rows(sources: Mapping[str, Any], name: str) -> Iterable[Mapping[str, Any]]:
    """A fresh walk of one relation, whether it is a list or a lazy factory."""
    source = sources.get(name)
    if source is None:
        return ()
    rows: Iterable[Mapping[str, Any]] = source() if callable(source) else source
    return rows


def _hash_join(
    left: Iterable[Mapping[str, Any]], right: Iterable[Mapping[str, Any]], on: str
) -> list[dict[str, Any]]:
    """Join two relations on a key by indexing the right side (OUT-005).

    This was a nested loop, so a joined outcome cost O(left x right)
    comparisons -- roughly 621 million at the illustrated scale, for one
    outcome. Indexing the right relation once makes it O(left + right).

    Row order is unchanged: matches are emitted in left order, and within one
    left row in right order, exactly as the nested loop produced them.

    An unhashable key cannot index, but it can still compare equal -- ``{} ==
    {}`` is true, and the nested loop matched such rows. They are kept aside and
    scanned linearly so they still match. A hashable key and an unhashable one
    never compare equal, so the two sets do not cross.
    """
    index: dict[Any, list[Mapping[str, Any]]] = {}
    unindexed: list[Mapping[str, Any]] = []
    for row in right:
        key = row.get(on)
        if key is None:
            # A row without the key matches nothing. Matching None to None joined
            # every keyless row to every other: 636 events became 767,016 rows.
            continue
        try:
            index.setdefault(_observation_key(key), []).append(row)
        except TypeError:
            unindexed.append(row)
    merged: list[dict[str, Any]] = []
    for row in left:
        key = row.get(on)
        if key is None:
            continue
        try:
            matches: Iterable[Mapping[str, Any]] = index.get(_observation_key(key)) or ()
        except TypeError:
            identity = _observation_key(key)
            matches = [other for other in unindexed if _observation_key(other.get(on)) == identity]
        for match in matches:
            merged.append({**row, **match})
    return merged


_DEFAULT_WORLD = "__package__"
# Runs whose dataset tables run_datasets keeps built, for paging.
_DATASET_TABLE_CACHE_LIMIT = 4


def _empirical_mode(build_path: Path) -> bool:
    """Whether this build seeds an actor population from a data asset."""
    path = build_path / "initialization.json"
    if not path.is_file():
        return False
    try:
        declared = json.loads(path.read_text())
    except (OSError, ValueError):
        return False
    return isinstance(declared, dict) and str(declared.get("mode", "")) == "empirical"


def _resolve_initializations(
    declared: list[Mapping[str, Any] | str] | None, build_path: Path
) -> list[dict[str, Any]]:
    """Normalize the worlds to realise into ``{id, data_source}`` entries.

    ``None`` means one world: whatever the package's own initialization says.
    Anything else is an explicit list, so the number of worlds is never implied
    -- a researcher who wants three states three, and one who says nothing runs
    one. Each named asset must already be in the build, so choosing a world at
    run time never loosens the package's provenance.
    """
    if declared is None:
        return [{"id": _DEFAULT_WORLD}]
    if isinstance(declared, str):
        # One data source. Iterated as given, "data/world.json" became a world
        # per character: "world 'd' names 'd'".
        declared = [declared]
    if not isinstance(declared, list):
        raise ValueError("RUN_PROTOCOL: initializations must be a list of worlds")
    if not declared:
        raise ValueError("RUN_PROTOCOL: initializations is empty; omit it to use the package's own")
    worlds: list[dict[str, Any]] = []
    seen: set[str] = set()
    for entry in declared:
        if isinstance(entry, str):
            world = {"id": Path(entry).stem, "data_source": entry}
        elif isinstance(entry, Mapping) and entry.get("data_source"):
            world = {
                "id": str(entry.get("id") or Path(str(entry["data_source"])).stem),
                "data_source": str(entry["data_source"]),
            }
        else:
            raise ValueError("RUN_PROTOCOL: each initialization needs a data_source")
        if world["id"] in seen or world["id"] == _DEFAULT_WORLD:
            raise ValueError(f"RUN_PROTOCOL: duplicate or reserved world id '{world['id']}'")
        # The world id goes into every run id the protocol creates, and the
        # engine refuses a run id that is not lowercase kebab-case -- but only
        # once the run exists, so `world_c.json` produced runs that failed on
        # their first turn, and failed is final: re-running the protocol landed
        # on the same failed runs. Underscored data file names are ordinary, so
        # this is refused here, before anything is created.
        if not _RUN_ID_SEGMENT.fullmatch(str(world["id"])):
            raise ValueError(
                f"RUN_PROTOCOL: world id '{world['id']}' (from "
                f"'{world['data_source']}') is not lowercase kebab-case, and every run "
                "id this protocol creates includes it; rename the file, or give the "
                'world an explicit id: {"id": "world-c", "data_source": ...}'
            )
        # ``build_path / x`` is just x when x is absolute, and follows ``..``
        # out of the build when it is not, so an existence check alone let any
        # readable JSON on the machine become the run's population -- and be
        # recorded in the manifest as the study's provenance. The asset must
        # resolve inside the build the run names.
        # Naming a world for a package that seeds nothing recorded a data
        # source in the manifest that no run ever read, so the provenance named
        # an asset the study never used.
        if not _empirical_mode(build_path):
            raise ValueError(
                f"RUN_PROTOCOL: world '{world['id']}' names a data source, but this build "
                "does not initialise from data; a world only means something for an "
                "empirically initialised package"
            )
        asset = (build_path / str(world["data_source"])).resolve()
        inside = asset.is_relative_to(build_path.resolve())
        if not inside or not asset.is_file():
            raise ValueError(
                f"RUN_PROTOCOL: world '{world['id']}' names '{world['data_source']}', which the "
                "build does not carry; add the asset to the package and recompile"
            )
        seen.add(world["id"])
        worlds.append(world)
    return worlds


def _refuse_retired_protocol_settings(protocol: Mapping[str, Any]) -> None:
    """Refuse a build that declares settings the run now decides.

    Such a build still carries them and nothing reads them, so it would quietly
    run one draw where it says three, and uncapped where it declares a cap --
    losing a spend guard the package stated. Checked wherever a run is
    dispatched, not only when a protocol is expanded: for a while the protocol
    route refused a build that the direct run path ran happily.
    """
    stale = [key for key in ("replications", "budgets") if protocol.get(key) not in (None, {}, 1)]
    if stale:
        raise ValueError(
            f"RUN_PROTOCOL: this build declares {', '.join(stale)}, which the run now "
            "decides and which nothing would read; recompile the specification and pass "
            "replications/max_events to the run"
        )


def _load_empirical_data(path: Path, data_ref: str) -> dict[str, Any]:
    """Load an empirical data asset into an origin-tagged initial-state envelope (AW-06)."""
    suffix = path.suffix.lower()
    if suffix == ".csv":
        import csv

        with path.open(newline="", encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
    elif suffix == ".json":
        rows = json.loads(path.read_text())
        if isinstance(rows, dict):
            rows = [rows]
    elif suffix == ".parquet":
        try:
            import pyarrow.parquet as pq  # type: ignore[import-untyped]

            table = pq.read_table(path)
            rows = table.to_pylist()
        except ImportError as exc:  # pragma: no cover - installation error path
            raise RuntimeError("PyArrow is required for Parquet data assets") from exc
    else:
        raise ValueError(f"DATA_SOURCE_INVALID: unsupported data format {suffix}")
    return {"origin": "imported", "data_source": data_ref, "rows": list(rows)}


def _apply_field_operations(
    payload: dict[str, Any], operations: list[dict[str, Any]]
) -> dict[str, Any]:
    """Apply field-level ``specification`` operations to a form payload (AW-02).

    Paths are dot segments with ``[n]`` list indices, e.g.
    ``specification.processes[0].executor.mode``. Only existing targets can be
    set; unknown segments raise ``PATCH_PATH`` so application is deterministic.
    """
    result: dict[str, Any] = json.loads(json.dumps(payload))
    for operation in operations:
        path = str(operation.get("path", ""))
        if not path.startswith("specification"):
            raise ValueError(f"PATCH_PATH: unsupported patch path '{path}'")
        if str(operation.get("op")) != "set":
            raise ValueError(f"PATCH_OP: unsupported operation '{operation.get('op')}'")
        value = operation.get("value")
        segments = path.split(".")[1:]
        node: Any = result
        for index, segment in enumerate(segments):
            is_last = index == len(segments) - 1
            if "[" in segment and segment.endswith("]"):
                name, raw_index = segment[:-1].split("[", 1)
                if not raw_index.isdigit():
                    raise ValueError(f"PATCH_PATH: invalid list index in '{segment}'")
                container = node.get(name)
                if not isinstance(container, list) or int(raw_index) >= len(container):
                    raise ValueError(f"PATCH_PATH: unknown target '{path}'")
                if is_last:
                    container[int(raw_index)] = value
                else:
                    node = container[int(raw_index)]
            else:
                if is_last:
                    if not isinstance(node, dict):
                        raise ValueError(f"PATCH_PATH: unknown target '{path}'")
                    node[segment] = value
                else:
                    if not isinstance(node, dict) or segment not in node:
                        raise ValueError(f"PATCH_PATH: unknown target '{path}'")
                    node = node[segment]
    return result


def _diff_form_fields(current: dict[str, Any], proposal: dict[str, Any]) -> list[dict[str, Any]]:
    """Derive field-level patch operations from a form proposal (AW-02)."""
    operations = []
    for top_level in ("processes", "theory", "domain", "protocol", "outcomes", "prompts"):
        if proposal.get(top_level) != current.get(top_level):
            operations.append(
                {
                    "path": f"specification.{top_level}",
                    "op": "set",
                    "value": proposal.get(top_level),
                }
            )
    return operations


class _DispatchProgress:
    """What a bounded dispatch saw, for classifying a failed pool (AW-13).

    ``returned`` says that a submitted worker came back with a result, and
    ``first_error`` holds the first exception a future carried. A pool failure
    with neither a result nor a changed run record is the one a missing
    ``__main__`` guard causes.
    """

    __slots__ = ("first_error", "returned")

    def __init__(self) -> None:
        self.returned = False
        self.first_error: BaseException | None = None


def _process_pool_failed(error: BaseException) -> RuntimeError:
    """One GENESIS error for a process pool that died before any cell started."""
    return RuntimeError(
        "PROCESS_POOL_FAILED: the process pool failed before any protocol cell "
        f"started ({type(error).__name__}: {error}); if execute_protocol was "
        "called from a script, its top-level code may need to be under "
        "if __name__ == '__main__':"
    )


def _dispatch_bounded(
    pool: Any,
    worker: Any,
    trials: list[str],
    max_in_flight: int,
    progress: _DispatchProgress | None = None,
) -> list[tuple[bool, str]]:
    """Bounded result-queue dispatch (AW-13).

    At most ``max_in_flight`` futures are in flight at once; results arrive on
    the queue and are collected in submission order, giving both backpressure
    and a deterministic result order. Each result is (ok, diagnostic) so a
    failure is reported rather than reduced to a bare False.

    ``progress``, when given, records whether a worker returned and the first
    future exception, which is how the process path tells a pool that never
    started a cell from one that broke after it had.
    """
    from concurrent.futures import FIRST_COMPLETED, Future, wait

    pending: dict[Future[tuple[bool, str]], int] = {}
    results: list[tuple[int, tuple[bool, str]]] = []
    next_index = 0
    try:
        while next_index < len(trials) or pending:
            while next_index < len(trials) and len(pending) < max(1, int(max_in_flight)):
                pending[pool.submit(worker, trials[next_index])] = next_index
                next_index += 1
            done, _ = wait(tuple(pending), return_when=FIRST_COMPLETED)
            for future in done:
                index = pending.pop(future)
                error = future.exception()
                if error is not None:
                    if progress is not None and progress.first_error is None:
                        progress.first_error = error
                    results.append((index, (False, f"{type(error).__name__}: {error}")))
                else:
                    if progress is not None:
                        progress.returned = True
                    outcome = future.result()
                    results.append(
                        (index, outcome if isinstance(outcome, tuple) else (bool(outcome), ""))
                    )
    except Exception:
        # A submit or wait failure leaves already-submitted futures behind. One
        # that finished before the failure is a worker that returned, even if
        # its result was never collected.
        if progress is not None:
            progress.returned = progress.returned or any(
                future.done() and not future.cancelled() and future.exception() is None
                for future in pending
            )
        raise
    results.sort(key=lambda item: item[0])
    return [outcome for _, outcome in results]


def _workflows_root() -> Path:
    """Resolve the workflow-package root (env override, repo, or workspace)."""
    configured = os.environ.get("GENESIS_WORKFLOWS")
    if configured:
        return Path(configured)
    repo_root = Path(__file__).resolve().parents[2]
    if (repo_root / "workflows").is_dir():
        return repo_root / "workflows"
    return Path("workflows")


def _run_trial_worker(
    workspace: str, trial_id: str, max_concurrency: int | Mapping[str, int] | None = None
) -> tuple[bool, str]:
    """Process-pool worker: opens its own coordinator and executes one trial.

    A fresh GenesisService per worker keeps SQLite connections process-local;
    the shared database is serialized by WAL plus busy timeout (AW-13).
    Returns (ok, diagnostic) so a failed realization reports WHY rather than
    disappearing into a bare "partial" protocol status.
    """
    service = GenesisService(workspace)
    try:
        service.execute_run(trial_id, max_concurrency=max_concurrency, _protocol_cell=True)
        status = str(service.get_run(trial_id)["status"])
        return (status == "completed", "" if status == "completed" else f"status={status}")
    except Exception as exc:
        return False, f"{type(exc).__name__}: {exc}"
    finally:
        service.close()


def _resolve_callable(reference: str | None) -> Any:
    """Resolve a declared ``module:attribute`` function reference (AW-07)."""
    if not reference or ":" not in reference:
        raise ValueError("EXECUTOR_UNAVAILABLE: function reference must use module:attribute form")
    module_name, _, attribute = reference.partition(":")
    if not all(part.isidentifier() for part in module_name.split(".")):
        # A relative or malformed module name raised a bare TypeError from the
        # import machinery, which named neither the reference nor the contract.
        raise ValueError(f"EXECUTOR_UNAVAILABLE: '{reference}' does not name an importable module")
    try:
        import importlib

        module = importlib.import_module(module_name)
        return getattr(module, attribute)
    except (ImportError, AttributeError) as exc:
        raise ValueError(
            f"EXECUTOR_UNAVAILABLE: cannot resolve function reference '{reference}'"
        ) from exc


_PACKAGE_REFERENCE_PREFIX = "package:"

# One lock per package-unique module name. ``importlib`` holds its own
# per-module lock, but loading a closure file by path bypasses it: without this
# a concurrent caller could see the module ``sys.modules`` holds while its
# top-level code is still executing, and a second caller could execute it again.
_PACKAGE_LOAD_LOCKS: dict[str, Any] = {}
_PACKAGE_LOAD_LOCKS_GUARD = threading.Lock()


def _package_load_lock(name: str) -> Any:
    """The re-entrant lock that makes one package module load once."""
    with _PACKAGE_LOAD_LOCKS_GUARD:
        lock = _PACKAGE_LOAD_LOCKS.get(name)
        if lock is None:
            lock = threading.RLock()
            _PACKAGE_LOAD_LOCKS[name] = lock
        return lock


def _package_reference_parts(reference: str | None) -> tuple[str, str] | None:
    """The module and function of a reserved ``package:<module>:<function>`` reference.

    Every reference that starts ``package:`` and has exactly two colons is
    reserved for package code, whether or not its parts are identifiers: the
    two-colon form never resolved as an outside reference (the attribute name
    would contain ``:``). ``package:<attribute>``, with one colon, is not a
    package reference and keeps today's outside ``module:attribute`` path.
    """
    if not isinstance(reference, str) or not reference.startswith(_PACKAGE_REFERENCE_PREFIX):
        return None
    parts = reference.split(":")
    if len(parts) != 3:
        return None
    return parts[1], parts[2]


def _package_closure_code_file(build_path: Path | None, module: str) -> Path | None:
    """The build's ``closure/code/<module>.py``, when ``module`` is one identifier."""
    if build_path is None or not module.isidentifier():
        return None
    candidate = build_path / "closure" / "code" / f"{module}.py"
    return candidate if candidate.is_file() else None


def _package_declaration_entry(
    build_path: Path | None, module: str, function: str
) -> tuple[bool, Mapping[str, Any] | None]:
    """The closure entry binding ``package:<module>:<function>``, read as YAML data.

    The declaration is read from the build's ``closure/code/declarations.yaml``,
    never from the editable package or the stored specification, and nothing is
    imported or run. The first item says whether the file could be read: ``True``
    when it is absent (which binds nothing) or reads as a mapping with a
    ``functions`` list, and ``False`` when a present file cannot be read -- it
    does not parse, is not a mapping, or carries no ``functions`` list. The
    second is the one entry whose ``module`` and ``function`` equal the
    reference's two parts, or ``None`` when no entry binds it.
    """
    if build_path is None:
        return True, None
    path = build_path / "closure" / "code" / "declarations.yaml"
    if not path.exists():
        return True, None
    try:
        document = yaml.safe_load(path.read_bytes())
    except Exception:  # noqa: BLE001 - an unreadable declaration refuses nothing
        return False, None
    if not isinstance(document, Mapping):
        return False, None
    entries = document.get("functions")
    if not isinstance(entries, list):
        return False, None
    for entry in entries:
        if (
            isinstance(entry, Mapping)
            and entry.get("module") == module
            and entry.get("function") == function
        ):
            return True, entry
    return True, None


def _package_declaration_digest(build_path: Path | None, module: str, function: str) -> str | None:
    """Digest of the one closure declaration entry that binds a package function.

    The digest is the sha256 of ``canonical_json(entry)``, so it changes with the
    declaration's content and not with its YAML formatting or comments, and an
    edit to another function's entry leaves it alone. No entry, or a file that
    cannot be read, has no digest.
    """
    _, entry = _package_declaration_entry(build_path, module, function)
    if entry is None:
        return None
    return hashlib.sha256(canonical_json(entry).encode("utf-8")).hexdigest()


def _package_source_digest(build_path: Path | None, module: str) -> str | None:
    """Digest of a package module's closure file, or None when the build lacks it."""
    code_file = _package_closure_code_file(build_path, module)
    if code_file is None:
        return None
    return hashlib.sha256(code_file.read_bytes()).hexdigest()


def _executor_code_source_digest(
    reference: str,
    build_path: Path | None = None,
    *,
    process_id: str | None = None,
) -> str | None:
    """Digest of the source a study-code reference names, outside or in the closure.

    For a process the restored build's ``outside_code.json`` lists, the digest
    is the one of the copy under ``outside_code/<process-id>/``: a listed
    process never falls back to ``sys.path``, and an absent copy has no digest.
    """
    package = _package_reference_parts(reference)
    if package is not None:
        return _package_source_digest(build_path, package[0])
    restored = _restored_outside_copy(build_path, process_id, reference)
    if restored is not None:
        return None if restored.located is None else _located_source_digest(restored.located)
    return _module_source_digest(reference.partition(":")[0])


class _ClosureSourceLoader(importlib.machinery.SourceFileLoader):
    """Load a closure file's bytes without reading or writing a bytecode cache.

    A compiled build's closure is immutable, and ``StudyCompiler._verify_closure``
    refuses every member ``package_closure.json`` does not list. Python's source
    loader writes ``closure/code/__pycache__/*.pyc`` when bytecode writing is
    enabled, which would make the next verification of the build fail. Compiling
    the bytes here keeps the closure exactly as compiled, without changing the
    interpreter's global ``sys.dont_write_bytecode`` setting.
    """

    def get_code(self, fullname: str) -> Any:
        source_path = self.get_filename(fullname)
        return compile(self.get_data(source_path), source_path, "exec", dont_inherit=True)


def _package_module_name(build_path: Path, module: str, reference: str) -> str:
    """The package-unique module name: the closure digest makes differing code differ."""
    build_manifest = json.loads((build_path / "build_manifest.json").read_text())
    digest = str(build_manifest.get("package_closure_digest", ""))
    if not digest:
        # Without the digest, two arbitrary closure trees would share one name.
        raise ValueError(
            f"EXECUTOR_UNAVAILABLE: cannot resolve package function reference "
            f"'{reference}': the build records no package_closure_digest"
        )
    return f"genesis_package_{digest[:16]}_{module}"


def _load_package_callable(build_path: Path | None, reference: str) -> Any:
    """Resolve a ``package:<module>:<function>`` reference from the build's closure.

    The module is loaded from ``closure/code/<module>.py`` by path, under a name
    derived from the build's ``package_closure_digest``, so it neither comes from
    the editable package nor shadows a module on ``sys.path``. A reference whose
    parts are not identifiers, whose file the closure does not carry, or whose
    attribute is absent or not callable is refused with ``EXECUTOR_UNAVAILABLE``.
    """
    package = _package_reference_parts(reference)
    if package is None:
        raise ValueError(
            f"EXECUTOR_UNAVAILABLE: '{reference}' is not a package:<module>:<function> reference"
        )
    module, function = package
    if not module.isidentifier() or not function.isidentifier():
        raise ValueError(
            f"EXECUTOR_UNAVAILABLE: '{reference}' does not name a package "
            "<module>:<function> of Python identifiers"
        )
    if build_path is None:
        raise ValueError(
            f"EXECUTOR_UNAVAILABLE: cannot resolve package function reference "
            f"'{reference}': the run names no build to load it from"
        )
    code_file = _package_closure_code_file(build_path, module)
    if code_file is None:
        raise ValueError(
            f"EXECUTOR_UNAVAILABLE: cannot resolve function reference '{reference}': "
            f"the build carries no closure/code/{module}.py"
        )
    name = _package_module_name(build_path, module, reference)
    # The lock is held across the load and the attribute lookup: the module is
    # registered before its top-level code runs, so another thread must wait
    # rather than see a half-initialised module or execute the code again.
    with _package_load_lock(name):
        loaded = sys.modules.get(name)
        if loaded is None:
            loader = _ClosureSourceLoader(name, str(code_file))
            spec = importlib.util.spec_from_file_location(name, code_file, loader=loader)
            if spec is None or spec.loader is None:
                raise ValueError(
                    f"EXECUTOR_UNAVAILABLE: cannot load closure/code/{module}.py for '{reference}'"
                )
            loaded = importlib.util.module_from_spec(spec)
            # Register before executing, and drop a partial module if its top-level
            # code raises, so a failed load leaves no half-initialised entry behind.
            sys.modules[name] = loaded
            try:
                spec.loader.exec_module(loaded)
            except BaseException:
                sys.modules.pop(name, None)
                raise
        try:
            attribute = getattr(loaded, function)
        except AttributeError as exc:
            raise ValueError(
                f"EXECUTOR_UNAVAILABLE: cannot resolve function reference '{reference}': "
                f"closure/code/{module}.py defines no '{function}'"
            ) from exc
        if not callable(attribute):
            raise ValueError(
                f"EXECUTOR_UNAVAILABLE: cannot resolve function reference '{reference}': "
                f"'{function}' in closure/code/{module}.py is not callable"
            )
        return attribute


_RESTORED_OUTSIDE_RECORD = "outside_code.json"
_RESTORED_OUTSIDE_MODULE_PREFIX = "genesis_outside_"


class _RestoredOutsideCopy(NamedTuple):
    """A listed process's restored outside copy and the digest its record names.

    ``located`` is what ``_locate_module_source_in`` finds under
    ``outside_code/<process-id>/``, or ``None`` when the copy is absent; the
    process is then still listed, so nothing may fall back to ``sys.path``.
    """

    located: tuple[str, Path, list[Path]] | None
    source_sha256: str | None


def _restored_outside_record(build_path: Path, process_id: str) -> Mapping[str, Any] | None:
    """The restored build's ``outside_code.json``, or ``None`` when it has none.

    A present record that cannot be read as a JSON object of entries refuses
    with ``EXECUTOR_UNAVAILABLE``: treating it as "nothing listed" would fall
    back to ``sys.path`` for exactly the processes it was meant to pin.
    """
    path = build_path / _RESTORED_OUTSIDE_RECORD
    if not path.is_file():
        return None
    root = f"outside_code/{process_id}"
    try:
        document = json.loads(path.read_text())
    except (OSError, ValueError) as exc:
        raise ValueError(
            f"EXECUTOR_UNAVAILABLE: cannot read {_RESTORED_OUTSIDE_RECORD} for the "
            f"restored copy under {root}/: {exc}"
        ) from exc
    if not isinstance(document, Mapping):
        raise ValueError(
            f"EXECUTOR_UNAVAILABLE: {_RESTORED_OUTSIDE_RECORD} for the restored copy "
            f"under {root}/ is not an object of entries"
        )
    return document


def _restored_outside_copy(
    build_path: Path | None, process_id: str | None, reference: str | None
) -> _RestoredOutsideCopy | None:
    """The restored copy a listed process reads, or ``None`` when it is not listed.

    A process is listed exactly when the build has ``outside_code.json``, the
    record has an entry under its id, and its reference is an outside
    ``module:attribute`` reference. The copy is the module or package the
    reference names, located under the one root
    ``outside_code/<process-id>/`` the way ``_locate_module_source`` locates it
    on a ``sys.path`` entry. The entry's reference differing from the process's
    reference, or nothing being found at the module path, makes the copy absent.
    """
    if build_path is None or not process_id or not reference:
        return None
    if _package_reference_parts(reference) is not None:
        return None
    record = _restored_outside_record(build_path, process_id)
    if record is None:
        return None
    entry = record.get(str(process_id))
    if entry is None:
        return None
    if not isinstance(entry, Mapping):
        raise ValueError(
            f"EXECUTOR_UNAVAILABLE: the {_RESTORED_OUTSIDE_RECORD} entry for "
            f"'outside_code/{process_id}/' is not an object of entries"
        )
    recorded = entry.get("source_sha256")
    source_sha256 = recorded if isinstance(recorded, str) else None
    if entry.get("reference") != reference:
        return _RestoredOutsideCopy(None, source_sha256)
    root = build_path / "outside_code" / str(process_id)
    located = _locate_module_source_in(root, reference.partition(":")[0])
    return _RestoredOutsideCopy(located, source_sha256)


def _restored_outside_module_name(reference: str, digest: str) -> str:
    """``genesis_outside_<digest16>_<module>``: the copy loads under no plain name."""
    module = reference.partition(":")[0].replace(".", "_")
    return f"{_RESTORED_OUTSIDE_MODULE_PREFIX}{digest[:16]}_{module}"


def _load_restored_outside_callable(
    reference: str, process_id: str, restored: _RestoredOutsideCopy
) -> Any:
    """Resolve an outside reference from a restored build's own copy of it.

    The copy is located before a byte is loaded and is hashed again from its
    files: an absent copy, one whose digest differs from the record's
    ``source_sha256``, and one whose record cannot be read are all refused with
    ``EXECUTOR_UNAVAILABLE`` rather than replaced from ``sys.path``. The copy
    then loads by path under ``genesis_outside_<digest16>_<module>`` -- a
    package from its ``__init__.py`` with its own directory as the submodule
    search location, and a dotted module from its one file -- once per name,
    registering it before its top-level code runs and dropping it if that code
    raises, exactly as ``_load_package_callable`` does for closure code.
    """
    root = f"outside_code/{process_id}"
    located = restored.located
    if located is None:
        raise ValueError(
            f"EXECUTOR_UNAVAILABLE: cannot resolve function reference '{reference}': "
            f"the restored build carries no {root}/ copy the record names"
        )
    digest = _located_source_digest(located)
    if restored.source_sha256 is None or digest != restored.source_sha256:
        raise ValueError(
            f"EXECUTOR_UNAVAILABLE: cannot resolve function reference '{reference}': "
            f"the {root}/ copy does not match the source_sha256 its record names"
        )
    _module_name, _, attribute = reference.partition(":")
    name = _restored_outside_module_name(reference, digest)
    kind, target, _files = located
    with _package_load_lock(name):
        loaded = sys.modules.get(name)
        if loaded is None:
            if kind == "package":
                spec = importlib.util.spec_from_file_location(
                    name,
                    target / "__init__.py",
                    submodule_search_locations=[str(target)],
                )
            else:
                spec = importlib.util.spec_from_file_location(name, target)
            if spec is None or spec.loader is None:
                raise ValueError(
                    f"EXECUTOR_UNAVAILABLE: cannot load the {root}/ copy for '{reference}'"
                )
            loaded = importlib.util.module_from_spec(spec)
            sys.modules[name] = loaded
            try:
                spec.loader.exec_module(loaded)
            except BaseException:
                sys.modules.pop(name, None)
                raise
        try:
            loaded_attribute = getattr(loaded, attribute)
        except AttributeError as exc:
            raise ValueError(
                f"EXECUTOR_UNAVAILABLE: cannot resolve function reference '{reference}': "
                f"the {root}/ copy defines no '{attribute}'"
            ) from exc
        if not callable(loaded_attribute):
            raise ValueError(
                f"EXECUTOR_UNAVAILABLE: cannot resolve function reference '{reference}': "
                f"'{attribute}' in the {root}/ copy is not callable"
            )
        return loaded_attribute


def _resolve_executor_callable(
    reference: str | None, build_path: Path | None, *, process_id: str | None = None
) -> Any:
    """Resolve a process's study-code reference: package code from the closure,
    a restored outside copy for a process ``outside_code.json`` lists, else outside."""
    if _package_reference_parts(reference) is not None:
        return _load_package_callable(build_path, str(reference))
    restored = _restored_outside_copy(build_path, process_id, reference)
    if restored is not None:
        return _load_restored_outside_callable(str(reference), str(process_id), restored)
    return _resolve_callable(reference)


def _executor_code_identity(
    processes: Iterable[Any], build_path: Path | None = None
) -> dict[str, dict[str, Any]]:
    """Source identity of the study code a build's processes run.

    Computational and stochastic executors name ``module:attribute`` code that
    lives outside the package, so the build hash does not pin it: the rules a
    study runs on could change while the build and run record stayed the same.
    Each such process is recorded with the digest of the module file the
    reference names (modules that file imports are not covered). The module
    file is hashed, not wherever the attribute happens to be defined, so the
    digest describes what the package points at.

    A ``package:<module>:<function>`` reference names a file in the build's own
    closure, so its digest is the sha256 of ``closure/code/<module>.py`` and the
    build path locates it. When an entry of the closure's
    ``code/declarations.yaml`` binds the reference, the record also carries
    ``declaration_sha256``, the digest of that entry (see
    ``_package_declaration_digest``). A reference that does not resolve is
    recorded with no digest; the run then fails as it always did, unless an
    override supplies the executor. Building the record never imports or runs
    the code, and reading a declaration refuses nothing.
    """
    identity: dict[str, dict[str, Any]] = {}
    for process in processes:
        if not isinstance(process, Mapping):
            continue
        reference = executor_code_reference(process)
        if not reference:
            continue
        try:
            digest = _executor_code_source_digest(
                reference, build_path, process_id=str(process.get("id"))
            )
        except Exception:  # noqa: BLE001 - a package must not break manifest building
            digest = None
        record: dict[str, Any] = {"reference": reference, "source_sha256": digest}
        package = _package_reference_parts(reference)
        if package is not None:
            try:
                declaration = _package_declaration_digest(build_path, *package)
            except Exception:  # noqa: BLE001 - a package must not break manifest building
                declaration = None
            if declaration is not None:
                record["declaration_sha256"] = declaration
        identity[str(process.get("id"))] = record
    return identity


def _used_extension_ids(build_path: Path | None) -> set[str]:
    """The extension ids a build's ``processes.json`` binds.

    Read only from the compiled build, so the manifest's extension record
    describes what the run's processes name rather than what the workspace
    happens to have registered. A build with no ``processes.json`` binds none.
    """
    if build_path is None:
        return set()
    processes_path = build_path / "processes.json"
    if not processes_path.is_file():
        return set()
    processes = json.loads(processes_path.read_text())
    used: set[str] = set()
    for process in processes:
        if not isinstance(process, Mapping):
            continue
        executor = process.get("executor")
        if not isinstance(executor, Mapping):
            continue
        if executor.get("mode") != "extension":
            continue
        extension_ref = executor.get("extension_ref")
        if isinstance(extension_ref, str) and extension_ref:
            used.add(extension_ref)
    return used


def _changed_used_extensions(
    manifest: Mapping[str, Any] | None,
    used: set[str],
    registry: ExtensionRegistry | None,
) -> dict[str, str]:
    """Used extensions whose frozen record no longer matches, by reason.

    Only extensions both bound by the build (``used``, read from its
    ``processes.json`` by ``_used_extension_ids``) and named in the frozen
    ``manifest["extensions"]`` with a non-empty string ``integrity_hash`` are
    compared. A record without the key -- a run frozen before #355 -- is not
    compared, and an extension the record names but the build never bound is
    not compared either, so a whole-registry record does not refuse a change to
    an extension the run never used. Only the integrity hash is compared: the
    version string does not pin code and may change alone.

    Missing counts as changed: a used extension the registry no longer holds,
    or a workspace with no registry at all, is refused by the same check.
    """
    if not isinstance(manifest, Mapping):
        return {}
    recorded = manifest.get("extensions")
    if not isinstance(recorded, Mapping):
        return {}
    registered = (
        {extension.id: extension for extension in registry.manifests()}
        if registry is not None
        else {}
    )
    changed: dict[str, str] = {}
    for extension_id in sorted(used):
        entry = recorded.get(extension_id)
        if not isinstance(entry, Mapping):
            continue
        frozen_hash = entry.get("integrity_hash")
        if not isinstance(frozen_hash, str) or not frozen_hash:
            continue
        extension = registered.get(extension_id)
        if extension is None:
            changed[extension_id] = "is no longer registered"
        elif extension.integrity_hash != frozen_hash:
            changed[extension_id] = "has changed"
    return changed


def _locate_module_source_in(root: Path, module_name: str) -> tuple[str, Path, list[Path]] | None:
    """Locate a ``module:attribute`` reference's source under one root, importing nothing.

    Returns ``("module", file, [file])`` for a module, and ``("package",
    directory, files)`` for a package with an ``__init__.py``, whose files are
    every ``*.py`` under it, sorted.
    """
    parts = module_name.split(".")
    if not all(part.isidentifier() for part in parts):
        return None
    target = root.joinpath(*parts)
    if (target / "__init__.py").is_file():
        files = sorted(path for path in target.rglob("*.py") if path.is_file())
        return "package", target, files
    module_file = target.with_suffix(".py")
    if module_file.is_file():
        return "module", module_file, [module_file]
    return None


def _locate_module_source(module_name: str) -> tuple[str, Path, list[Path]] | None:
    """Locate the file or package a ``module:attribute`` reference names.

    Walks ``sys.path`` without importing anything, because importing runs code.
    Returns ``("module", file, [file])`` for a module, and ``("package",
    directory, files)`` for a package with an ``__init__.py``, whose files are
    every ``*.py`` under it, sorted.
    """
    for entry in sys.path:
        located = _locate_module_source_in(Path(entry or "."), module_name)
        if located is not None:
            return located
    return None


def _located_source_contents(located: tuple[str, Path, list[Path]]) -> list[tuple[Path, bytes]]:
    """Read each located file once, in the order the digest covers it."""
    return [(path, path.read_bytes()) for path in located[2]]


def _located_source_digest_from(
    located: tuple[str, Path, list[Path]], contents: list[tuple[Path, bytes]]
) -> str:
    """The digest ``_module_source_digest`` computes over already-read source."""
    kind, target, _files = located
    if kind == "module":
        return hashlib.sha256(contents[0][1]).hexdigest()
    digest = hashlib.sha256()
    for path, content in contents:
        digest.update(str(path.relative_to(target)).encode())
        digest.update(b"\0")
        digest.update(content)
    return digest.hexdigest()


def _located_source_digest(located: tuple[str, Path, list[Path]]) -> str:
    """The digest ``_module_source_digest`` computes over located source."""
    return _located_source_digest_from(located, _located_source_contents(located))


def _module_source_digest(module_name: str) -> str | None:
    """Digest of the source a ``module:attribute`` reference names, or None.

    The file is found by walking ``sys.path`` rather than by importing, because
    importing runs code: locating ``pkg.mod`` through the import system executes
    ``pkg/__init__.py``, so merely building a manifest ran a study's module-level
    code, and a package that raised aborted the run.

    A reference naming a package covers every module under it. A package's
    ``__init__.py`` is usually re-exports, so hashing it alone left the file that
    actually defines the executor unpinned: editing it changed no digest, and a
    resumed run or a replay was accepted under different rules.
    """
    located = _locate_module_source(module_name)
    return None if located is None else _located_source_digest(located)


def _is_clean_process_segment(process_id: str) -> bool:
    """Whether a process id is one safe path segment for ``code/outside/``."""
    return (
        bool(process_id)
        and "/" not in process_id
        and "\\" not in process_id
        and process_id
        not in {
            ".",
            "..",
        }
    )


def _write_outside_code_copy(
    destination: Path,
    process_id: str,
    module_name: str,
    located: tuple[str, Path, list[Path]],
    contents: list[tuple[Path, bytes]],
) -> list[str]:
    """Write a carried outside copy under ``code/outside/<process-id>/``.

    A module is written at its one file, and a package with every ``*.py`` under
    it at its relative path, so a re-export writes the same layout a first
    export does. The bytes written are the ones whose digest was checked.
    """
    kind, target, _files = located
    module_base = Path(*module_name.split("."))
    copies: list[tuple[str, bytes]] = []
    if kind == "module":
        copies.append((module_base.with_suffix(".py").as_posix(), contents[0][1]))
    else:
        for path, content in contents:
            relative = (module_base / path.relative_to(target)).as_posix()
            copies.append((relative, content))
    paths: list[str] = []
    for relative, content in copies:
        target_path = destination / "code" / "outside" / process_id / relative
        target_path.parent.mkdir(parents=True, exist_ok=True)
        target_path.write_bytes(content)
        paths.append(target_path.relative_to(destination).as_posix())
    return sorted(paths)


def _bundle_study_code_entry(
    process_id: str,
    record: Mapping[str, Any],
    destination: Path,
    build_path: Path | None = None,
) -> dict[str, Any]:
    """One reproducibility bundle's record of a process's study code.

    A package entry only says ``carried`` when the bundle's closure copy hashes
    to the run's recorded digest. An outside entry for a process the restored
    build's ``outside_code.json`` lists reads only that build's restored copy:
    an absent copy is ``not_located`` and a changed one ``digest_differs``,
    never a replacement from ``sys.path``. Every other outside entry is located
    on ``sys.path`` the way ``_module_source_digest`` locates it. In both cases
    its bytes are copied only when their digest equals the recorded
    ``source_sha256``. Nothing is imported or executed, and a copy that cannot
    be shown to match is named missing.
    """
    reference = record.get("reference")
    source_sha256 = record.get("source_sha256")
    entry: dict[str, Any] = {"reference": reference, "source_sha256": source_sha256}
    package = _package_reference_parts(reference if isinstance(reference, str) else None)
    if package is not None:
        entry["location"] = "package"
        module = package[0]
        relative = f"package/code/{module}.py" if module.isidentifier() else None
        copy = destination / relative if relative is not None else None
        if copy is not None and copy.is_file():
            if _file_digest(copy) == source_sha256:
                entry["status"] = "carried"
                entry["paths"] = [relative]
                return entry
            entry["status"] = "missing"
            entry["reason"] = "digest_differs"
            return entry
        entry["status"] = "missing"
        entry["reason"] = "not_located"
        return entry
    entry["location"] = "outside"
    if not _is_clean_process_segment(process_id):
        entry["status"] = "missing"
        entry["reason"] = "unsafe_path"
        return entry
    if not source_sha256:
        entry["status"] = "missing"
        entry["reason"] = "not_recorded"
        return entry
    module_name = (reference if isinstance(reference, str) else "").partition(":")[0]
    # A process the restored build's record lists is read only from the copy
    # under outside_code/<process-id>/; only an unlisted process (or a build
    # without the record, as every compiled build is) reaches sys.path. Asking
    # the record first also keeps an unreadable record a refusal rather than a
    # silent fallback for exactly the processes it was meant to pin.
    restored = _restored_outside_copy(
        build_path, process_id, reference if isinstance(reference, str) else None
    )
    if restored is not None:
        located = restored.located
        if located is None:
            entry["status"] = "missing"
            entry["reason"] = "not_located"
            return entry
        # Read each file once: the digest is computed over the same bytes that
        # are written, so a change between the two cannot make a carried copy
        # differ from the run's recorded digest.
        contents = _located_source_contents(located)
        if _located_source_digest_from(located, contents) != source_sha256:
            entry["status"] = "missing"
            entry["reason"] = "digest_differs"
            return entry
        entry["status"] = "carried"
        entry["paths"] = _write_outside_code_copy(
            destination, process_id, module_name, located, contents
        )
        return entry
    located = _locate_module_source(module_name)
    if located is None:
        entry["status"] = "missing"
        entry["reason"] = "not_located"
        return entry
    # Read each file once: the digest is computed over the same bytes that are
    # written, so a change between the two cannot make a carried copy differ
    # from the run's recorded digest.
    contents = _located_source_contents(located)
    if _located_source_digest_from(located, contents) != source_sha256:
        entry["status"] = "missing"
        entry["reason"] = "digest_differs"
        return entry
    entry["status"] = "carried"
    entry["paths"] = _write_outside_code_copy(
        destination, process_id, module_name, located, contents
    )
    return entry


def _bundle_executor_code_record(
    manifest: Mapping[str, Any], destination: Path, build_path: Path | None = None
) -> dict[str, dict[str, Any]]:
    """The bundle manifest's record of every entry of the run's study code."""
    identity = manifest.get("executor_code")
    if not isinstance(identity, Mapping) or not identity:
        return {}
    record: dict[str, dict[str, Any]] = {}
    for process_id, entry in identity.items():
        source = entry if isinstance(entry, Mapping) else {}
        record[str(process_id)] = _bundle_study_code_entry(
            str(process_id), source, destination, build_path
        )
    return record


_MISSING_CODE_REASONS = frozenset({"not_recorded", "not_located", "digest_differs", "unsafe_path"})


def _refuse_code_mismatch(text: str) -> NoReturn:
    raise ValueError(f"IMPORT_CODE_MISMATCH: {text}")


def _validate_bundle_executor_code(
    bundle_manifest: Mapping[str, Any], run_manifest: Mapping[str, Any], source_path: Path
) -> None:
    """Check a bundle's study-code record against the run it claims to carry.

    A record that is present is validated whole: every run entry must appear,
    every record entry must name a run entry, and every carried copy must match
    the run's recorded ``source_sha256`` at the layout its reference names. No
    study code is imported or executed. A bundle with no record is not checked
    here, so older bundles import as they did.
    """
    if "executor_code" not in bundle_manifest:
        return
    record = bundle_manifest.get("executor_code")
    identity = run_manifest.get("executor_code")
    if not isinstance(identity, Mapping):
        _refuse_code_mismatch("the run manifest's executor_code is not a mapping")
    if not isinstance(record, Mapping):
        _refuse_code_mismatch("the bundle manifest's executor_code record is not a mapping")
    unknown = sorted(str(key) for key in set(record) - set(identity))
    if unknown:
        _refuse_code_mismatch(
            f"the record names process '{unknown[0]}' that the run manifest's executor_code lacks"
        )
    absent = sorted(str(key) for key in set(identity) - set(record))
    if absent:
        _refuse_code_mismatch(
            f"the record has no entry for process '{absent[0]}' of the run manifest"
        )
    named_paths: set[str] = set()
    outside_root = source_path / "code" / "outside"
    for key, entry in record.items():
        process_id = str(key)
        source = identity.get(key)
        if not isinstance(entry, Mapping):
            _refuse_code_mismatch(f"the record entry for process '{process_id}' is not a mapping")
        if not isinstance(source, Mapping):
            _refuse_code_mismatch(
                f"the run manifest's executor_code entry for '{process_id}' is not a mapping"
            )
        for field in ("reference", "source_sha256", "location", "status"):
            if field not in entry:
                _refuse_code_mismatch(
                    f"the record entry for process '{process_id}' lacks '{field}'"
                )
        if entry["reference"] != source.get("reference"):
            _refuse_code_mismatch(
                f"process '{process_id}' records a reference the run manifest does not"
            )
        if entry["source_sha256"] != source.get("source_sha256"):
            _refuse_code_mismatch(
                f"process '{process_id}' records a source_sha256 the run manifest does not"
            )
        status = entry["status"]
        location = entry["location"]
        if not isinstance(status, str) or status not in {"carried", "missing"}:
            _refuse_code_mismatch(f"process '{process_id}' has unknown status {status!r}")
        if not isinstance(location, str) or location not in {"package", "outside"}:
            _refuse_code_mismatch(f"process '{process_id}' has unknown location {location!r}")
        reference = entry["reference"]
        package_parts = _package_reference_parts(reference if isinstance(reference, str) else None)
        is_package = package_parts is not None
        expected_location = "package" if is_package else "outside"
        if location != expected_location:
            _refuse_code_mismatch(
                f"process '{process_id}' is recorded as {location} but its reference is "
                f"{expected_location} code"
            )
        paths = entry.get("paths")
        if status == "carried":
            if not isinstance(paths, list) or not paths:
                _refuse_code_mismatch(f"carried process '{process_id}' names no paths")
            if len({str(path) for path in paths}) != len(paths):
                _refuse_code_mismatch(f"process '{process_id}' names a path twice")
            for path in paths:
                if not isinstance(path, str) or not _is_contained_relative(path):
                    _refuse_code_mismatch(f"process '{process_id}' names unsafe path '{path}'")
            if package_parts is not None:
                module = package_parts[0]
                if not module.isidentifier():
                    _refuse_code_mismatch(
                        f"process '{process_id}' names a package reference that is "
                        "not an identifier"
                    )
                expected = f"package/code/{module}.py"
                if paths != [expected]:
                    _refuse_code_mismatch(
                        f"package process '{process_id}' does not name '{expected}'"
                    )
                if not (source_path / expected).is_file():
                    _refuse_code_mismatch(
                        f"package process '{process_id}' has no carried copy '{expected}'"
                    )
                if _file_digest(source_path / expected) != entry["source_sha256"]:
                    _refuse_code_mismatch(
                        f"package process '{process_id}' copy '{expected}' fails its "
                        "recorded source_sha256"
                    )
                named_paths.add(expected)
            else:
                if not _is_clean_process_segment(process_id):
                    _refuse_code_mismatch(
                        f"outside process '{process_id}' is not one clean path segment"
                    )
                module_name = str(reference).partition(":")[0]
                parts = module_name.split(".")
                if not all(part.isidentifier() for part in parts):
                    _refuse_code_mismatch(
                        f"outside process '{process_id}' names a reference that is not a module"
                    )
                process_root = f"code/outside/{process_id}/"
                module_path = "/".join(parts) + ".py"
                exact = process_root + module_path
                package_prefix = process_root + "/".join(parts) + "/"
                strings = [str(path) for path in paths]
                if strings == [exact]:
                    copy = source_path / exact
                    if not copy.is_file():
                        _refuse_code_mismatch(
                            f"outside process '{process_id}' has no carried copy '{exact}'"
                        )
                    if _file_digest(copy) != entry["source_sha256"]:
                        _refuse_code_mismatch(
                            f"outside process '{process_id}' copy '{exact}' fails its "
                            "recorded source_sha256"
                        )
                    named_paths.add(exact)
                elif all(path.startswith(package_prefix) for path in strings):
                    digest = hashlib.sha256()
                    for path in sorted(strings):
                        copy = source_path / path
                        if not copy.is_file():
                            _refuse_code_mismatch(
                                f"outside process '{process_id}' has no carried copy '{path}'"
                            )
                        relative = path[len(package_prefix) :]
                        if not relative:
                            _refuse_code_mismatch(
                                f"outside process '{process_id}' names an empty package path"
                            )
                        digest.update(relative.encode())
                        digest.update(b"\0")
                        digest.update(copy.read_bytes())
                        named_paths.add(path)
                    if digest.hexdigest() != entry["source_sha256"]:
                        _refuse_code_mismatch(
                            f"outside package process '{process_id}' does not match its "
                            "recorded source_sha256 at the layout of its reference"
                        )
                else:
                    _refuse_code_mismatch(
                        f"outside process '{process_id}' names a path outside the layout "
                        f"of its reference: {', '.join(strings[:3])}"
                    )
        else:
            if "paths" in entry:
                _refuse_code_mismatch(f"missing process '{process_id}' names paths")
            reason = entry.get("reason")
            if not isinstance(reason, str) or reason not in _MISSING_CODE_REASONS:
                _refuse_code_mismatch(
                    f"missing process '{process_id}' has unknown reason {reason!r}"
                )
    if outside_root.is_dir():
        for path in sorted(outside_root.rglob("*")):
            if not path.is_file():
                continue
            relative = path.relative_to(source_path).as_posix()
            if relative not in named_paths:
                _refuse_code_mismatch(
                    f"bundle carries code file '{relative}' that no carried record names"
                )


def _restore_bundle_outside_code(
    source_path: Path, build_dir: Path, bundle_manifest: Mapping[str, Any] | None
) -> None:
    """Restore a bundle's verified outside copies into the reconstructed build.

    Each carried ``outside`` entry of the bundle's ``executor_code`` record is
    copied from ``code/outside/<process-id>/`` to
    ``outside_code/<process-id>/`` at the same relative layout, and a
    ``outside_code.json`` record names the reference, the run's
    ``source_sha256`` and the sorted build-relative paths written. Nothing is
    imported or executed. A bundle with no record, or with only ``missing`` and
    package entries, restores nothing and writes no record.
    """
    if not isinstance(bundle_manifest, Mapping):
        return
    identity = bundle_manifest.get("executor_code")
    if not isinstance(identity, Mapping):
        return
    record: dict[str, dict[str, Any]] = {}
    for key, entry in identity.items():
        if not isinstance(entry, Mapping):
            continue
        if entry.get("status") != "carried" or entry.get("location") != "outside":
            continue
        process_id = str(key)
        reference = entry.get("reference")
        source_sha256 = entry.get("source_sha256")
        paths = entry.get("paths")
        if (
            not isinstance(reference, str)
            or not isinstance(source_sha256, str)
            or not isinstance(paths, list)
        ):
            raise ValueError(
                f"IMPORT_BUILD: outside process '{process_id}' has an incomplete record"
            )
        process_root = f"code/outside/{process_id}/"
        restored: list[str] = []
        for path in paths:
            if not isinstance(path, str) or not path.startswith(process_root):
                raise ValueError(
                    f"IMPORT_BUILD: outside process '{process_id}' names a path outside its layout"
                )
            relative = path[len(process_root) :]
            if not _is_contained_relative(relative):
                raise ValueError(f"IMPORT_BUILD: unsafe outside code path '{path}'")
            # Read the member once and write those exact bytes: the import check
            # verified this file against the run's recorded source_sha256.
            content = (source_path / path).read_bytes()
            target = build_dir / "outside_code" / process_id / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(content)
            restored.append(target.relative_to(build_dir).as_posix())
        if restored:
            record[process_id] = {
                "reference": reference,
                "source_sha256": source_sha256,
                "paths": sorted(restored),
            }
    if not record:
        return
    (build_dir / "outside_code.json").write_text(
        json.dumps(record, sort_keys=True, indent=2) + "\n"
    )


def _changed_executor_code(
    frozen: Mapping[str, Any], current: Mapping[str, Mapping[str, Any]]
) -> list[str]:
    """Processes whose frozen, resolved study code no longer matches.

    The declaration is compared only when the frozen record carries
    ``declaration_sha256``: a run frozen before declarations were recorded keeps
    resuming and replaying as it did, whatever the closure's declarations say.
    """
    changed: list[str] = []
    for process_id, record in frozen.items():
        if not isinstance(record, Mapping) or not record.get("source_sha256"):
            continue
        now = current.get(str(process_id))
        if (
            now is None
            or now.get("reference") != record.get("reference")
            or now.get("source_sha256") != record.get("source_sha256")
            or (
                record.get("declaration_sha256") is not None
                and now.get("declaration_sha256") != record.get("declaration_sha256")
            )
        ):
            changed.append(str(process_id))
    return sorted(changed)


def _marked_process_ids(processes: Iterable[Any]) -> list[str]:
    """Sorted ids of the build's deterministic processes supplied at run time.

    Compile accepts such a process only with ``supplied_at_run_time: true``, and
    only on ``deterministic``. The build's ``processes.json`` is the record the
    run-start check and the replay child both read, so no compile or build
    change is needed to find them.
    """
    marked: list[str] = []
    for process in processes:
        if not isinstance(process, Mapping):
            continue
        executor = process.get("executor")
        if (
            isinstance(executor, Mapping)
            and executor.get("mode") == "deterministic"
            and executor.get("supplied_at_run_time")
        ):
            marked.append(str(process.get("id")))
    return sorted(marked)


_OUTSIDE_CODE_LABELS: dict[str, Any] = {
    "outside_code": True,
    "opaque": True,
    "supplied_by_caller": False,
    "effects_checked": False,
}
_UNKNOWN_PACKAGE_CODE_LABELS: dict[str, Any] = {
    "outside_code": False,
    "opaque": "unknown",
    "supplied_by_caller": False,
    "effects_checked": False,
}
_UNDECLARED_PACKAGE_CODE_LABELS: dict[str, Any] = {
    "outside_code": False,
    "opaque": True,
    "supplied_by_caller": False,
    "effects_checked": False,
}
_DECLARED_PACKAGE_CODE_LABELS: dict[str, Any] = {
    "outside_code": False,
    "opaque": False,
    "supplied_by_caller": False,
    "effects_checked": True,
}
_CALLER_CODE_LABELS: dict[str, Any] = {
    "outside_code": False,
    "opaque": True,
    "supplied_by_caller": True,
    "effects_checked": False,
}


def _process_code_labels(
    processes: Iterable[Any], build_path: Path | None = None
) -> dict[str, dict[str, Any]]:
    """The labels a run manifest states for each process whose code is study code.

    A process qualifies when it has an ``executor_code`` entry -- a
    computational or stochastic process with a non-empty reference -- or is a
    ``deterministic`` process the build marks ``supplied_at_run_time: true``.
    An outside ``module:attribute`` reference is code outside the package, and
    no package declaration can name it, so it is opaque. A
    ``package:<module>:<function>`` reference is package code: an entry of the
    build's ``closure/code/declarations.yaml`` that binds it makes it declared
    and not opaque, no binding entry makes it opaque, and a file that cannot be
    read leaves ``opaque`` ``"unknown"`` rather than a guess. A marked process is
    supplied by the caller and opaque.

    ``effects_checked`` states whether the run's runtime applies the declared
    ``writes`` to every result it commits for the process: ``True`` exactly for
    declared package code, because that is the one case in which a binding entry
    was read. It is ``False`` for outside code, undeclared package code,
    caller-supplied code and an unreadable declarations file. A manifest
    attached before this slice keeps its three-key entries; an absent
    ``effects_checked`` means "not stated", never ``true`` or ``false``.

    The labels are read from the build alone: the declaration is YAML data, so
    nothing is imported, resolved or hashed, and nothing is refused. A reference
    is classified from its text with the same ``_package_reference_parts`` test
    the loader uses.
    """
    records = [process for process in processes if isinstance(process, Mapping)]
    marked = set(_marked_process_ids(records))
    labels: dict[str, dict[str, Any]] = {}
    for process in records:
        process_id = str(process.get("id"))
        reference = executor_code_reference(process)
        if not reference:
            if process_id in marked:
                labels[process_id] = dict(_CALLER_CODE_LABELS)
            continue
        package = _package_reference_parts(reference)
        if package is None:
            labels[process_id] = dict(_OUTSIDE_CODE_LABELS)
            continue
        readable, entry = _package_declaration_entry(build_path, *package)
        if not readable:
            labels[process_id] = dict(_UNKNOWN_PACKAGE_CODE_LABELS)
        elif entry is not None:
            labels[process_id] = dict(_DECLARED_PACKAGE_CODE_LABELS)
        else:
            labels[process_id] = dict(_UNDECLARED_PACKAGE_CODE_LABELS)
    return labels


def _declared_package_writes(
    processes: Iterable[Any], build_path: Path | None = None
) -> dict[str, Mapping[str, Any]]:
    """The ``writes`` each declaration-bound process's entry names, read as YAML data.

    A process is checked at run time exactly when an entry of the build's
    ``closure/code/declarations.yaml`` binds its ``package:<module>:<function>``
    reference -- the same lookup ``_process_code_labels`` makes, from the same
    build and without importing or running anything. A bound entry with no
    ``writes``, or with a non-mapping ``writes``, states that the function writes
    nothing, so it is recorded as an empty mapping and admits no effect. Outside
    code, undeclared package code and an unreadable declarations file are left
    out, and the runtime does not check them.
    """
    declared: dict[str, Mapping[str, Any]] = {}
    if build_path is None:
        return declared
    for process in processes:
        if not isinstance(process, Mapping):
            continue
        reference = executor_code_reference(process)
        if not reference:
            continue
        package = _package_reference_parts(reference)
        if package is None:
            continue
        readable, entry = _package_declaration_entry(build_path, *package)
        if not readable or entry is None:
            continue
        writes = entry.get("writes")
        declared[str(process.get("id"))] = writes if isinstance(writes, Mapping) else {}
    return declared


def _parse_json_object(text: str) -> dict[str, Any]:
    """Extract the first JSON object embedded in a model response."""
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end <= start:
        raise ValueError("PROPOSAL_INVALID: model response contains no JSON object")
    try:
        value = json.loads(text[start : end + 1])
    except json.JSONDecodeError as exc:
        raise ValueError(f"PROPOSAL_INVALID: response JSON is malformed: {exc}") from exc
    if not isinstance(value, dict):
        raise ValueError("PROPOSAL_INVALID: response JSON must be an object")
    return value


def _degraded_parameters(response: Any) -> list[str]:
    """The parameters a response's provider downgraded, if it records any."""
    metadata = getattr(response, "metadata", None)
    if not isinstance(metadata, Mapping):
        return []
    degraded = metadata.get("degraded_parameters")
    if not isinstance(degraded, list | tuple):
        return []
    return [str(key) for key in degraded]


def _joined_relation_name(left: str, right: str, on: str) -> str:
    """The name a joined relation is held under while outcomes are evaluated.

    It carries `on`: two outcomes joining the same pair on different keys shared
    one relation, and because every plan is built before any is evaluated, the
    last declaration won for both. An outcome's result then changed because of a
    different outcome declared beside it.
    """
    return f"{left}+{right}+{on}"


def _validate_canonical_sections(
    candidate: Mapping[str, Any], canonical: Mapping[str, Any]
) -> None:
    """Validate every canonical section of a drafted specification.

    A `remove /study` patch deleted a whole section, and the bare index raised
    KeyError: not a ValueError, so it escaped the elicitation repair loop and the
    route reported 404, as if the session did not exist. A missing section is an
    invalid draft, and the assistant is asked to correct it like any other.
    """
    for section, model in canonical.items():
        if not isinstance(candidate.get(section), Mapping):
            raise ValueError(
                f"the patch leaves no '{section}' section; every canonical section must "
                "remain, so edit its fields instead of removing it"
            )
        model.model_validate(candidate[section])


def _level_text(level: Any) -> str:
    """How a factor level is spelled on a command line."""
    if isinstance(level, bool):
        return "true" if level else "false"
    return str(level).lower()


# Fields a run acquires from import or from execution. POST /runs stored
# whatever the body contained, so these became a way to read arbitrary JSON
# and to replace a run's outcomes.
_RUN_CREATE_RESERVED = frozenset({"imported_datasets", "imported_outcomes", "outcomes"})
_CONTENT_DIGEST = re.compile(r"^[0-9a-f]{64}$")


def _proposal_validation_error(exc: ValidationError) -> ValueError:
    """A proposal that fails validation, named as a client error.

    Pydantic wraps a ``PATCH_PATH`` value error in its own message, which has
    no domain-code prefix and was reported as an internal fault.
    """
    messages: list[str] = []
    for error in exc.errors():
        message = str(error.get("msg", ""))
        prefix = "Value error, "
        if message.startswith(prefix):
            message = message[len(prefix) :]
        if message:
            messages.append(message)
    text = "; ".join(messages) or "accepted proposal is not a valid patch"
    code = text.split(":", 1)[0]
    if not re.fullmatch(r"[A-Z][A-Z0-9_]*", code):
        text = f"PROPOSAL_INVALID: {text}"
    return ValueError(text)


def _bundle_records(path: Path, what: str) -> list[dict[str, Any]]:
    """A bundle member that must be a list of records.

    Invalid JSON, or a JSON value that is not that list, used to surface as an
    internal fault.
    """
    try:
        loaded = json.loads(path.read_text())
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"IMPORT_RUN: {what} is not valid JSON") from exc
    if not isinstance(loaded, list) or any(not isinstance(row, dict) for row in loaded):
        raise ValueError(f"IMPORT_RUN: {what} must be a list of records")
    return loaded


def _event_has_purge_marker(event: Mapping[str, Any], marker: str) -> bool:
    if event.get("raw_response") == marker or event.get("parsed_response") == marker:
        return True
    for nested_name in ("metadata", "payload"):
        nested = event.get(nested_name)
        if isinstance(nested, Mapping) and (
            nested.get("raw_response") == marker or nested.get("parsed_response") == marker
        ):
            return True
    return False


def _safe_path_name(value: str, what: str) -> str:
    """One path segment, refused if it could reach outside its directory.

    An imported run's id is caller-supplied and was interpolated straight into a
    build path, so "../../pwned" escaped the workspace entirely.
    """
    text = str(value)
    if not text or text in {".", ".."} or any(sep in text for sep in ("/", "\\", "\x00")):
        raise ValueError(
            f"IMPORT_RUN: {what} '{text}' is not a single path-safe name; it must not "
            "contain a path separator or climb out of the workspace"
        )
    return text


def _validated_max_events(value: Any, code: str) -> int | None:
    """The event cap as a positive int, or None.

    Only the protocol route used to check this, and it checked a value it then
    stored uncoerced: a cap of "5" passed the check as an int and was stored as
    a string, so the plan reported a cap the run never applied. A cap of 0 or a
    bool reached the runtime unexamined and produced a zero-event run reported
    as complete.
    """
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{code}: max_events must be a whole number of events")
    if value < 1:
        raise ValueError(f"{code}: max_events must be at least 1")
    return int(value)


def _validated_block(payload: dict[str, Any], name: str, allowed: frozenset[str]) -> dict[str, Any]:
    """Return the nested authoring block for one artifact, rejecting unknown keys."""
    block = payload.get(name)
    if block is None:
        return {}
    if not isinstance(block, dict):
        raise ValueError(f"INVALID_FIELD: {name} must be an object")
    # Stored forms carry what the service once wrote by default; it declares nothing.
    block = drop_legacy_defaults(name, block)
    unsupported = sorted(set(block) - allowed)
    if unsupported:
        # A key that used to be accepted gets the sentence saying where it went,
        # so authoring and compilation refuse it for the same stated reason.
        retired = {**RETIRED_KEYS.get(name, {}), **UNREAD_KEYS.get(name, {})}
        hints = [f"{key} -- {retired[key]}" for key in unsupported if key in retired]
        detail = "; ".join(hints) if hints else ", ".join(unsupported)
        raise ValueError(f"INVALID_FIELD: unsupported {name} field(s): {detail}")
    return block


def _check_profile_drift(
    profile_id: str,
    configured: Mapping[str, Any],
    compiled: Mapping[str, Any],
    build_hash: str,
) -> None:
    """Fail loudly when the runtime profile drifts from the compiled package (AW-10).

    Compares provider, model, endpoint (base URL/timeout), and the scientific
    parameters that can affect execution.
    """
    mismatches = []
    if str(configured.get("provider", "")) != str(compiled.get("provider", "")):
        mismatches.append("provider")
    if str(configured.get("model", "")) != str(compiled.get("model", "")):
        mismatches.append("model")
    compiled_endpoint = str(compiled.get("endpoint_ref", "") or "")
    runtime_base = str(configured.get("base_url", "") or "")
    # endpoint_ref is documented as a name resolved from local configuration,
    # and is resolved to a profile before this runs. Comparing that name with a
    # base URL could never match, so a package bound to a named profile was
    # refused on every run. Only an endpoint written as a URL is compared.
    if (
        "://" in compiled_endpoint
        and runtime_base
        and compiled_endpoint.rstrip("/") != runtime_base.rstrip("/")
    ):
        mismatches.append("endpoint")
    # A run sends the profile's parameters merged with the package's, the
    # package's winning. Only a key the profile adds reaches the request without
    # the package having set it; a profile that merely omits a package key sends
    # exactly what the package declares, and requiring equality refused it.
    added = sorted(
        set(dict(configured.get("parameters", {}))) - set(dict(compiled.get("parameters", {})))
    )
    if added:
        mismatches.append(f"parameters ({', '.join(added)} not set by the package)")
    if mismatches:
        raise ValueError(
            f"MODEL_PROFILE_DRIFT: runtime profile '{profile_id}' differs from the "
            f"compiled package on: {', '.join(mismatches)} (build {build_hash[:12]})"
        )


# Operational profile settings describe how a run talks to a provider, never what
# it asks. They sit beside ``parameters`` rather than inside it: ``parameters`` is
# sent in every request body and compared for drift, and neither applies to how
# many calls run at once or how often a busy provider is retried (CON-002).
OPERATIONAL_PROFILE_FIELDS = ("max_concurrency", "max_retries")
# Every field a stored model profile may carry, across provider kinds. A payload
# naming anything else -- a typo such as "time_out" -- is refused rather than
# accepted with the intended setting silently left at its default (M15).
MODEL_PROFILE_FIELDS = frozenset(
    {
        "id",
        "provider",
        "model",
        "parameters",
        "version",
        "base_url",
        "api_key_env",
        "api_key",
        "timeout",
        "pool",
        "seed",
        "echo",
        *OPERATIONAL_PROFILE_FIELDS,
    }
)


def _refuse_unknown_profile_fields(payload: Mapping[str, Any]) -> None:
    unknown = sorted(set(payload) - MODEL_PROFILE_FIELDS)
    if unknown:
        raise ValueError(f"INVALID_FIELD: unsupported model profile field(s): {', '.join(unknown)}")


MAX_CONCURRENCY_LIMIT = 64
MAX_RETRIES_LIMIT = 10


def _bounded_int(value: Any, code: str, name: str, minimum: int, maximum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not minimum <= value <= maximum:
        raise ValueError(f"{code}: {name} must be an integer between {minimum} and {maximum}")
    return int(value)


def _operational_profile_fields(
    payload: Mapping[str, Any], *, supports_retries: bool
) -> dict[str, Any]:
    """Validated operational settings for a model profile (CON-002)."""
    parameters = payload.get("parameters")
    if isinstance(parameters, Mapping):
        misplaced = sorted(set(parameters) & set(OPERATIONAL_PROFILE_FIELDS))
        if misplaced:
            raise ValueError(
                f"MODEL_PARAMETERS: {', '.join(misplaced)} are operational settings; set "
                "them on the profile itself, because parameters are sent to the provider"
            )
    # ``None`` resets a field to its default, so an update can clear it.
    concurrency = payload.get("max_concurrency")
    retries = payload.get("max_retries")
    fields: dict[str, Any] = {
        "max_concurrency": _bounded_int(
            1 if concurrency is None else concurrency,
            "MAX_CONCURRENCY",
            "max_concurrency",
            1,
            MAX_CONCURRENCY_LIMIT,
        )
    }
    # Validated even where it does not apply, so a malformed value is refused
    # rather than silently discarded.
    checked_retries = _bounded_int(
        DEFAULT_MAX_RETRIES if retries is None else retries,
        "MODEL_RETRIES",
        "max_retries",
        0,
        MAX_RETRIES_LIMIT,
    )
    if supports_retries:
        fields["max_retries"] = checked_retries
    return fields


def _concurrency_override(value: Any) -> int | dict[str, int] | None:
    """Normalize a per-run ``max_concurrency`` override (CON-003).

    One integer applies to every model profile the run uses; a mapping sets it
    per profile and leaves the others at their profile's own value.
    """
    if value is None:
        return None
    if isinstance(value, Mapping):
        override: dict[str, int] = {}
        for profile_id, limit in value.items():
            if not isinstance(profile_id, str) or not profile_id:
                raise ValueError("MAX_CONCURRENCY: override keys must be model profile ids")
            override[profile_id] = _bounded_int(
                limit,
                "MAX_CONCURRENCY",
                f"max_concurrency for '{profile_id}'",
                1,
                MAX_CONCURRENCY_LIMIT,
            )
        return override
    return _bounded_int(value, "MAX_CONCURRENCY", "max_concurrency", 1, MAX_CONCURRENCY_LIMIT)


def _replayed_result(record: Mapping[str, Any], *, source_run_id: str, process_id: str) -> Any:
    """Rebuild a recorded invocation's full committed result, not only outputs."""
    from genesis.runtime import ProcessResult

    return ProcessResult(
        outputs=dict(record.get("outputs") or {}),
        state_effects=dict(record.get("state_effects") or {}),
        events=tuple(record.get("events") or ()),
        scheduling_effects=tuple(record.get("scheduling_effects") or ()),
        metadata={
            "recorded": True,
            "source_run_id": source_run_id,
            "process_id": process_id,
        },
    )


class _SelectiveExecutor:
    """Partial-replay dispatcher: frozen invocations replay recorded outputs,
    everything else executes through the live fallback executor.

    The frozen prefix is a research guarantee, so a divergence inside it is an
    error rather than a silent live invocation: an invocation inside the frozen
    prefix with no matching recording means the replayed trajectory no longer
    follows the recorded one, and continuing would generate new content where
    the researcher expects fixed evidence.
    """

    def __init__(
        self,
        records: list[Any],
        *,
        frozen_keys: set[tuple[Any, ...]],
        fallback: Any,
        source_run_id: str,
        process_id: str,
        phase_boundary: int | float | None = None,
        inclusive: bool = False,
        known_keys: set[tuple[Any, ...]] | None = None,
    ):
        self._records = list(records)
        self._frozen_keys = frozen_keys
        self._fallback = fallback
        self.source_run_id = source_run_id
        self.process_id = process_id
        self._phase_boundary = phase_boundary
        # An event boundary sits INSIDE a phase, so the whole boundary phase
        # counts as prefix for an invocation with no source counterpart.
        self._inclusive = inclusive
        # Every invocation of this process the SOURCE performed, frozen or not.
        # An invocation the source made after the boundary is a legitimate
        # suffix invocation and re-executes live; one the source never made is
        # a divergence when it lands inside the prefix.
        self._known_keys = set(known_keys or frozen_keys)

    @staticmethod
    def _key(invocation: ProcessInvocation) -> tuple[Any, ...]:
        actors = tuple(invocation.actor_ids) if invocation.actor_ids else ()
        return (invocation.phase, invocation.attempt, actors)

    def _diverged(self, invocation: ProcessInvocation, key: tuple[Any, ...]) -> ValueError:
        return ValueError(
            "REPLAY_PREFIX_DIVERGED: the frozen prefix of run "
            f"'{self.source_run_id}' has no recorded invocation of "
            f"'{self.process_id}' at phase={invocation.phase} "
            f"attempt={invocation.attempt} actors={list(key[2])}; "
            "the replayed trajectory diverged from the recorded one before the "
            "boundary, so the prefix cannot be held fixed"
        )

    def execute(self, invocation: ProcessInvocation) -> Any:
        key = self._key(invocation)
        # A phase boundary freezes every invocation at phase < N (see
        # _frozen_invocation_keys); phase >= N is the re-executed suffix. An
        # event boundary cannot order a never-recorded invocation within its own
        # phase, so that phase is prefix too.
        within_prefix = self._phase_boundary is not None and (
            invocation.phase <= self._phase_boundary
            if self._inclusive
            else invocation.phase < self._phase_boundary
        )
        if key in self._frozen_keys:
            # Actor-parity matching, equivalent to _RecordedExecutor: prefer the
            # record with identical actors, then any record for the phase.
            for record in self._records:
                if (
                    record.get("phase") == invocation.phase
                    and record.get("attempt") == invocation.attempt
                    and (record.get("actors") == key[2] or not key[2])
                ):
                    return _replayed_result(
                        record,
                        source_run_id=self.source_run_id,
                        process_id=self.process_id,
                    )
            # Only actor-less (legacy) recordings may match on phase alone.
            for record in self._records:
                if (
                    record.get("phase") == invocation.phase
                    and record.get("attempt") == invocation.attempt
                    and not record.get("actors")
                ):
                    return _replayed_result(
                        record,
                        source_run_id=self.source_run_id,
                        process_id=self.process_id,
                    )
            # The key was declared frozen but carries no usable record.
            raise self._diverged(invocation, key)
        # An invocation the source also performed (after the boundary) is a
        # legitimate suffix invocation even inside the boundary phase.
        if within_prefix and key not in self._known_keys:
            raise self._diverged(invocation, key)
        if self._fallback is None:
            raise RuntimeError(
                f"REPLAY_EXECUTION: no live executor for unfrozen process '{self.process_id}'"
            )
        return self._fallback.execute(invocation)


class _FrozenPrefixGuard:
    """Reject generation inside the frozen prefix for an unrecorded process.

    A process the source run never performed (or performed only after the
    boundary) receives no recorded substitute, so nothing otherwise stopped its
    live executor from being invoked inside the prefix — a branch that changes
    a condition can make a previously idle generative process fire there. That
    would produce new content in the stretch of trajectory the researcher
    declared fixed, so it is an error; outside the prefix the live executor
    runs normally.
    """

    def __init__(
        self,
        fallback: Any,
        *,
        source_run_id: str,
        process_id: str,
        phase_boundary: int | float,
        inclusive: bool = False,
    ):
        self._fallback = fallback
        self.source_run_id = source_run_id
        self.process_id = process_id
        self._phase_boundary = phase_boundary
        # An event boundary sits INSIDE a phase. A never-recorded invocation
        # cannot be ordered against that event, so the whole boundary phase is
        # treated as prefix: refusing a suffix invocation is recoverable (pick a
        # phase boundary), generating inside a frozen prefix is not.
        self._inclusive = inclusive

    def execute(self, invocation: ProcessInvocation) -> Any:
        inside = (
            invocation.phase <= self._phase_boundary
            if self._inclusive
            else invocation.phase < self._phase_boundary
        )
        if inside:
            raise ValueError(
                "REPLAY_PREFIX_DIVERGED: generative process "
                f"'{self.process_id}' would run at phase={invocation.phase}, "
                f"inside the frozen prefix of run '{self.source_run_id}', but the "
                "source run recorded no invocation there; the prefix cannot be "
                "held fixed"
                + (
                    ". An event boundary cannot order an unrecorded invocation "
                    "within its own phase, so the whole phase is treated as "
                    "prefix; use a phase boundary to re-execute inside it."
                    if self._inclusive
                    else ""
                )
            )
        if self._fallback is None:
            raise RuntimeError(
                f"REPLAY_EXECUTION: no live executor for unfrozen process '{self.process_id}'"
            )
        return self._fallback.execute(invocation)


class _ConformanceExecutor:
    """Record one declaration-bound executor's calls without changing them.

    The wrapper calls the wrapped ``execute`` exactly once and puts the same
    result back, or re-raises the same exception, so a watched run behaves as an
    unwatched one. The entry is appended before the call so the list keeps the
    order in which the calls were made; its result or error is filled in before
    the runtime's effect check runs.
    """

    def __init__(
        self,
        executor: Any,
        *,
        calls: list[dict[str, Any]],
        process_id: str,
        declaration_id: str,
        reference: str,
    ):
        self._executor = executor
        self._calls = calls
        self.process_id = process_id
        self.declaration_id = declaration_id
        self.reference = reference

    def execute(self, invocation: ProcessInvocation) -> Any:
        entry: dict[str, Any] = {
            "process_id": self.process_id,
            "declaration_id": self.declaration_id,
            "reference": self.reference,
            "phase": invocation.phase,
            "actor_ids": tuple(invocation.actor_ids or ()),
            "invocation_id": str(invocation.invocation_id),
            "invocation": invocation,
            "executor": self._executor,
            "result": None,
            "error": None,
        }
        self._calls.append(entry)
        try:
            result = self._executor.execute(invocation)
        except BaseException as exc:
            entry["error"] = exc
            raise
        entry["result"] = result
        return result


class _RecordedExecutor:
    """Replay substitution: returns recorded outputs without a provider call.

    Selects the recorded output whose invocation coordinates match the current
    invocation (phase, attempt, actors). An invocation the source run never
    performed has no faithful recording, so it raises rather than substituting
    an unrelated record: replay must not present another actor's or round's
    artifact as ``recorded``.
    """

    def __init__(
        self,
        records: list[Mapping[str, Any]],
        *,
        source_run_id: str,
        process_id: str,
    ):
        self._records = list(records)
        self.source_run_id = source_run_id
        self.process_id = process_id

    def _select(self, invocation: ProcessInvocation) -> Mapping[str, Any]:
        """The recorded invocation matching these coordinates (whole record)."""
        actors = tuple(invocation.actor_ids) if invocation.actor_ids else ()
        for record in self._records:
            if (
                record["phase"] == invocation.phase
                and record["attempt"] == invocation.attempt
                and (record["actors"] == actors or not actors)
            ):
                return record
        # Legacy recordings carry NO actor identity; only those may be matched
        # on phase and attempt alone. A recording that names a different actor
        # is another actor's evidence, not this invocation's.
        for record in self._records:
            if (
                record["phase"] == invocation.phase
                and record["attempt"] == invocation.attempt
                and not record["actors"]
            ):
                return record
        raise ValueError(
            "REPLAY_RECORD_MISSING: no recorded invocation of "
            f"'{self.process_id}' in run '{self.source_run_id}' matches "
            f"phase={invocation.phase} attempt={invocation.attempt} "
            f"actors={list(actors)}; the replayed trajectory diverged from the "
            "recorded one"
        )

    def execute(self, invocation: ProcessInvocation) -> Any:
        return _replayed_result(
            self._select(invocation),
            source_run_id=self.source_run_id,
            process_id=self.process_id,
        )


def _replay_resume_refusal(child_id: str, source_id: str, cause: str) -> str:
    """The one message a replay child that cannot continue as a replay gets.

    It names the child and its source and says how to make it resumable again,
    because the child keeps its status: restoring or importing the source and
    resuming once more is the recovery, not starting over.
    """
    return (
        f"REPLAY_RESUME_REFUSED: replay child '{child_id}' of run '{source_id}' "
        f"cannot continue as a replay: {cause}; restore or import run '{source_id}' "
        "and resume it again, or start a new replay of a run in this workspace"
    )


def _origin(url: Any) -> tuple[str, str, int | None]:
    parsed = urlparse(str(url))
    try:
        port = parsed.port
    except ValueError:
        port = -1  # a malformed port is no port any well-formed origin has
    return (parsed.scheme, (parsed.hostname or "").lower(), port)


def _durability_refusal(path: Path, detail: str) -> str:
    """The message a workspace gets when its settings file cannot select a mode."""
    return f'DURABILITY_MODE_INVALID: {path}: {detail}; "durability" must be "durable" or "fast"'


def _workspace_durability(workspace: Path) -> Literal["durable", "fast"]:
    """Read the workspace's durability mode from ``.genesis/settings.json``.

    The file is a JSON object whose ``"durability"`` is ``"durable"`` or
    ``"fast"``; other keys are ignored, and a missing file or key is durable.
    Anything else refuses the open rather than silently running durable: a
    researcher who mistyped ``"fast"`` should be told, not left guessing. A
    file that cannot be read is refused the same way.
    """
    path = workspace / ".genesis" / "settings.json"
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return "durable"
    except (OSError, UnicodeDecodeError) as exc:
        raise ValueError(_durability_refusal(path, f"it cannot be read: {exc}")) from exc
    try:
        settings = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(_durability_refusal(path, f"it is not valid JSON: {exc}")) from exc
    if not isinstance(settings, dict):
        raise ValueError(
            _durability_refusal(path, f"it is not a JSON object: {type(settings).__name__}")
        )
    if "durability" not in settings:
        return "durable"
    value = settings["durability"]
    if value == "durable" or value == "fast":
        return cast(Literal["durable", "fast"], value)
    raise ValueError(_durability_refusal(path, f'"durability" is {value!r}'))


def _read_model_profiles(path: Path) -> dict[str, dict[str, Any]]:
    """Read a workspace's local model-profile store; an absent store is empty."""
    if not path.exists():
        return {}
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise ValueError("MODEL_PROFILES: profile store must be an object")
    return {
        str(profile_id): dict(profile)
        for profile_id, profile in value.items()
        if isinstance(profile, dict)
    }


def model_profile_warnings(
    profiles: Mapping[str, Mapping[str, Any]],
    models: Iterable[Mapping[str, Any]],
    processes: Iterable[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Warn about each called package model whose local profile does not exist.

    A run builds an executor only for generative and semantic-evaluator
    processes, and resolves each such model with ``_runtime_profile`` -- the
    profile id is ``_runtime_profile_id``. Neither the compiler nor package
    inspection may read the workspace's profile store, so a package model no
    profile resolves stayed silent until a run refused it. This reports it at
    the workspace-aware views, from the run's own rule.
    """
    bound = {
        str(binding["model_profile"])
        for process in processes
        for binding in [process.get("executor")]
        if isinstance(binding, Mapping)
        and binding.get("mode") in {"generative", "semantic-evaluator"}
        and binding.get("model_profile")
    }
    if not bound:
        return []
    warnings: list[dict[str, Any]] = []
    reported: set[str] = set()
    for model in models:
        model_id = str(model.get("id") or "")
        if not model_id or model_id in reported or model_id not in bound:
            continue
        if str(model.get("provider") or "") not in SUPPORTED_MODEL_PROVIDERS:
            continue
        named = str(model.get("endpoint_ref") or "")
        profile_id = GenesisService._runtime_profile_id(model_id, model)
        if profile_id in profiles:
            continue
        reported.add(model_id)
        path = (
            f"/models/{model_id}/endpoint_ref"
            if named and "://" not in named
            else f"/models/{model_id}"
        )
        warnings.append(
            {
                "code": "MODEL_PROFILE_UNRESOLVED",
                "severity": "warning",
                "path": path,
                "message": (
                    f"model '{model_id}' is bound by a process a run would call, but no "
                    f"local model profile has the id '{profile_id}' it resolves to, so a "
                    "run would refuse it with MODEL_PROFILE. Create a local model profile "
                    f"'{profile_id}', or set the model's endpoint_ref to the id of an "
                    "existing one."
                ),
            }
        )
    return warnings


def workspace_model_profile_warnings(
    workspace: str | Path,
    models: Iterable[Mapping[str, Any]],
    processes: Iterable[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """The profile warnings a workspace adds to a package's own warnings.

    Reading the store is best-effort by design: an unreadable store adds nothing
    and leaves the compile or preview exactly as it was.
    """
    store = Path(workspace).expanduser().resolve() / ".genesis" / "model-profiles.json"
    try:
        profiles = _read_model_profiles(store)
    except Exception:  # noqa: BLE001 - refusing an unreadable store is the run's preflight
        return []
    return model_profile_warnings(profiles, models, processes)


def run_estimated_cost_summary(
    events: Iterable[Mapping[str, Any]], executions: Iterable[Any]
) -> dict[str, Any]:
    """Sum a run's estimated cost and count what was unpriced or of unknown cost.

    A model-call event is one whose ``metadata`` is a mapping whose ``usage`` is
    a mapping; its price is the ``estimated_cost`` beside them. One that carries
    no numeric price (``bool`` is not a number here) is counted as unpriced.
    Each execution entry's ``discarded_calls`` is read by the rule #211 wrote:
    an entry that predates its keys, or one it cannot check, counts all its
    calls as unknown; only a well-formed one adds its priced cost to the total.

    ``total`` is ``None`` when nothing was priced, so a priced zero stays
    distinguishable from no price at all. Nothing here raises on a record's
    contents, and the events are consumed once, as they are read.
    """
    total: float | None = None
    priced_results = 0
    unpriced_results = 0
    discarded_priced = 0
    discarded_unpriced = 0
    discarded_unknown = 0

    for event in events:
        if not isinstance(event, Mapping):
            continue
        metadata = event.get("metadata")
        if not isinstance(metadata, Mapping) or not isinstance(metadata.get("usage"), Mapping):
            continue
        cost = metadata.get("estimated_cost")
        if isinstance(cost, (int, float)) and not isinstance(cost, bool):
            priced_results += 1
            total = cost if total is None else total + cost
        else:
            unpriced_results += 1

    for entry in executions:
        if not isinstance(entry, Mapping):
            continue
        discarded = entry.get("discarded_calls")
        if not isinstance(discarded, Mapping):
            continue
        calls = discarded.get("calls")
        if not isinstance(calls, int) or isinstance(calls, bool) or calls < 0:
            continue
        priced = discarded.get("priced")
        unpriced = discarded.get("unpriced")
        estimated = discarded.get("estimated_cost")
        if (
            isinstance(priced, int)
            and not isinstance(priced, bool)
            and priced >= 0
            and isinstance(unpriced, int)
            and not isinstance(unpriced, bool)
            and unpriced >= 0
            and isinstance(estimated, (int, float))
            and not isinstance(estimated, bool)
            and priced + unpriced <= calls
        ):
            discarded_priced += priced
            discarded_unpriced += unpriced
            discarded_unknown += calls - priced - unpriced
            total = estimated if total is None else total + estimated
        else:
            discarded_unknown += calls

    return {
        "total": total,
        "priced_results": priced_results,
        "unpriced_results": unpriced_results,
        "discarded_priced": discarded_priced,
        "discarded_unpriced": discarded_unpriced,
        "discarded_unknown": discarded_unknown,
        "incomplete": unpriced_results + discarded_unpriced + discarded_unknown > 0,
    }


# ---- a full replay's result comparison (Issue #333, note T6, d124) ----------

# Engine row fields naming the run that made the row (T6, criterion 6). Only
# these are reduced; every other value, study data included, is compared as
# stored.
_REPLAY_IDENTITY_FIELDS = (
    "artifact_id",
    "event_id",
    "invocation_id",
    "instance_id",
    "producer_event",
)
_REPLAY_IDENTITY_LIST_FIELDS = ("lineage", "parent_events", "input_refs")


class _ReplaySurfaceUnreadable(Exception):
    """A surface the comparison could not read, with the side that failed."""

    def __init__(self, surface: str, side: str, error: str):
        super().__init__(error)
        self.surface = surface
        self.side = side
        self.error = error


def _replay_canonical(value: Any) -> str:
    """Canonical JSON, so projections and rows compare and sort deterministically."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)


_CONFORMANCE_COMPARED_FIELDS: tuple[str, ...] = (
    "status",
    "outputs",
    "state_effects",
    "events",
    "scheduling_effects",
)
_CONFORMANCE_NOT_COMPARED_FIELDS: tuple[str, ...] = ("metadata",)


def _conformance_canonical(value: Any) -> dict[str, Any]:
    """The canonical form of one captured call's result or raised exception.

    A ``ProcessResult`` -- or a mapping, which an executor returns as one -- is
    reduced to the five compared fields, each the SHA-256 hex digest of its
    canonical plain value. ``metadata`` is not compared: the runtime adds to it,
    and it is not committed as state, outcome or dataset. An exception is
    reduced to its type name and message. Two calls agree exactly when their
    canonical forms are equal.
    """
    if isinstance(value, BaseException):
        return {"exception": type(value).__name__, "message": str(value)}
    if isinstance(value, Mapping):
        value = ProcessResult(outputs=value)
    return {
        name: hashlib.sha256(_replay_canonical(_plain(getattr(value, name))).encode()).hexdigest()
        for name in _CONFORMANCE_COMPARED_FIELDS
    }


def _conformance_differing_fields(first: Mapping[str, Any], second: Mapping[str, Any]) -> list[str]:
    """The compared fields on which two canonical forms disagree.

    An exception form names no compared field, so any difference involving one
    is reported as ``["exception"]``: an exception never agrees with a result,
    and two exceptions agree only when both type and message agree.
    """
    exception_form = {"exception", "message"}
    if set(first) == exception_form or set(second) == exception_form:
        return [] if first == second else ["exception"]
    return [name for name in _CONFORMANCE_COMPARED_FIELDS if first[name] != second[name]]


def _conformance_failed_by(child: Mapping[str, Any]) -> Mapping[str, Any] | None:
    """The child's last execution's ``failed_by`` reason, when it recorded one.

    A fresh conformance child has one execution; on a resumed child the last
    execution is the one that settled it, which is the reason it stopped.
    """
    executions = child.get("executions") or []
    if not executions:
        return None
    last = executions[-1]
    failed_by = last.get("failed_by") if isinstance(last, Mapping) else None
    return failed_by if isinstance(failed_by, Mapping) else None


def _conformance_status(
    child: Mapping[str, Any], functions: list[dict[str, Any]]
) -> tuple[str, str | None]:
    """The Issue's ordered status table, read top to bottom.

    Row 1 (a called function disagreed) is read before row 2 (the child's replay
    mismatched), which is read before row 3 (the replay was not comparable, or
    the child settled without one), row 4 (a declaration-bound process was never
    called) and row 5 (conforms). Only row 5 returns ``conforms``.
    """
    if any(entry.get("disagreed") for entry in functions):
        return "does_not_conform", "function_disagreed"
    result = child.get("replay_result")
    if isinstance(result, Mapping) and result.get("status") == "mismatched":
        return "does_not_conform", "replay_mismatched"
    child_status = str(child.get("status"))
    failed_by = _conformance_failed_by(child)
    settled_mismatch = (
        child_status == "failed"
        and isinstance(failed_by, Mapping)
        and failed_by.get("kind") == _REPLAY_RESULT_MISMATCH
    )
    if (
        (isinstance(result, Mapping) and result.get("status") == "not_comparable")
        or result is None
        or not (child_status == "completed" or settled_mismatch)
    ):
        return "incomplete", "replay_not_comparable"
    if any(entry.get("calls") == 0 for entry in functions):
        return "incomplete", "function_not_called"
    return "conforms", None


def _replay_reduce_identity(
    value: Any,
    identity: str,
    catalog_ids: tuple[str, ...],
    own_catalog_id: str | None = None,
) -> Any:
    """Reduce one engine id by its known format, using that side's identity.

    The three formats are the engine's own (``_invocation_id_for`` and the
    artifact stores): run-id first for an invocation, event or attempt artifact;
    catalog id first for a declared artifact instance; otherwise the value is
    compared as it is. Only engine identity fields reach here.
    """
    if not isinstance(value, str) or not identity:
        return value
    run_prefix = f"{identity}-"
    if value.startswith(run_prefix):
        return value[len(run_prefix) :]
    candidates = (own_catalog_id,) if own_catalog_id else catalog_ids
    for catalog_id in sorted(candidates, key=len, reverse=True):
        marker = f"{catalog_id}-{identity}-"
        if value.startswith(marker):
            return f"{catalog_id}-{value[len(marker) :]}"
    return value


def _replay_identity_list(value: Any, identity: str, catalog_ids: tuple[str, ...]) -> Any:
    """Reduce each element of a ``lineage``/``parent_events`` value.

    A dataset row carries these as a JSON string (``_parquet_safe``), an event
    row as a list; both are reduced element by element under the build's
    artifact catalog, because a lineage element names a consumed input whose
    catalog id may differ from the row's own.
    """
    items: Any = value
    if isinstance(value, str):
        try:
            decoded = json.loads(value)
        except (TypeError, ValueError):
            return value
        if not isinstance(decoded, list):
            return value
        items = decoded
    if isinstance(items, (list, tuple)):
        return [_replay_reduce_identity(item, identity, catalog_ids) for item in items]
    return value


def _replay_identity_exposures(value: Any, identity: str, catalog_ids: tuple[str, ...]) -> Any:
    """Reduce each exposure's ``source_artifact_id`` by the engine's id formats.

    A dataset row carries ``exposures`` as JSON text (``_parquet_safe``), an
    event row as a list. Only the engine-written ``source_artifact_id`` is
    reduced; every other key, ``recipient_ids`` included, is compared as stored.
    """
    items: Any = value
    if isinstance(value, str):
        try:
            decoded = json.loads(value)
        except (TypeError, ValueError):
            return value
        if not isinstance(decoded, list):
            return value
        items = decoded
    if not isinstance(items, (list, tuple)):
        return value
    reduced: list[Any] = []
    for item in items:
        if isinstance(item, Mapping) and "source_artifact_id" in item:
            mapped = dict(item)
            mapped["source_artifact_id"] = _replay_reduce_identity(
                item["source_artifact_id"], identity, catalog_ids
            )
            reduced.append(mapped)
        else:
            reduced.append(item)
    return reduced


def _replay_mapped_row(
    row: Mapping[str, Any],
    identity: str,
    catalog_ids: tuple[str, ...],
    study_fields: frozenset[str],
) -> dict[str, Any]:
    """One outcome or dataset row with its engine identity reduced.

    ``study_fields`` are the names the dataset's ``fields`` step or the outcome's
    declared output gives to study data: a value under one of them is compared
    exactly even when its name is an identity field's. ``experiment_id`` is not
    compared at all; ``size`` (the payload byte length) and ``context_hash`` (a
    hash over the run's context) embed the run's identity and so cannot be equal
    in a faithful replay.
    """
    declared = row.get("declared_artifact_id")
    own_catalog_id = declared if isinstance(declared, str) and declared else None
    mapped: dict[str, Any] = {}
    for key, value in row.items():
        # A declared study field is study data and is compared exactly, before
        # any engine exclusion: an outcome or dataset may legitimately name a
        # field ``size``, ``experiment_id``, ``context_hash`` or an identity list.
        if key in study_fields:
            mapped[key] = value
            continue
        if key in {"experiment_id", "size", "context_hash"}:
            continue
        if key == "run_id":
            mapped[key] = "<run>" if isinstance(value, str) and value == identity else value
        elif key in _REPLAY_IDENTITY_FIELDS:
            own = own_catalog_id if key in {"artifact_id", "instance_id"} else None
            mapped[key] = _replay_reduce_identity(value, identity, catalog_ids, own)
        elif key in _REPLAY_IDENTITY_LIST_FIELDS:
            mapped[key] = _replay_identity_list(value, identity, catalog_ids)
        elif key == "exposures":
            mapped[key] = _replay_identity_exposures(value, identity, catalog_ids)
        else:
            mapped[key] = value
    return mapped


def _replay_mapped_dictionary(entry: Any, study_fields: frozenset[str]) -> Any:
    """A dataset dictionary entry with the engine's ``experiment_id`` column left out.

    The column records the run's grouping, not its trajectory, and a replay's
    ``experiment_id`` is null; a dataset that declares ``experiment_id`` as a
    study field keeps it compared, as the row field already does.
    """
    if "experiment_id" in study_fields or not isinstance(entry, Mapping):
        return entry
    columns = entry.get("columns")
    if not isinstance(columns, Mapping) or "experiment_id" not in columns:
        return entry
    mapped = dict(entry)
    mapped["columns"] = {key: value for key, value in columns.items() if key != "experiment_id"}
    return mapped


def _replay_outcome_study_fields(
    definition: Mapping[str, Any], schemas: Mapping[str, Any]
) -> frozenset[str]:
    """The names an outcome's declared output gives to study data (criterion 6)."""
    names: set[str] = set()
    aggregation = definition.get("aggregation")
    if isinstance(aggregation, Mapping):
        for key in ("field", "select"):
            if isinstance(aggregation.get(key), str):
                names.add(str(aggregation[key]))
    grouping = definition.get("grouping")
    if isinstance(grouping, list):
        names.update(str(item) for item in grouping if isinstance(item, str))
    for predicate in definition.get("filters") or []:
        if isinstance(predicate, Mapping) and isinstance(predicate.get("field"), str):
            names.add(str(predicate["field"]))
    join = definition.get("join")
    if isinstance(join, Mapping) and isinstance(join.get("on"), str):
        names.add(str(join["on"]))
    window = definition.get("window")
    if isinstance(window, Mapping) and isinstance(window.get("time_field"), str):
        names.add(str(window["time_field"]))
    schema_ref = definition.get("output_schema")
    if isinstance(schema_ref, str):
        schema = schemas.get(schema_ref)
        properties = schema.get("properties") if isinstance(schema, Mapping) else None
        if isinstance(properties, Mapping):
            names.update(str(key) for key in properties)
    return frozenset(names)


def _replay_dataset_study_fields(definition: Mapping[str, Any]) -> frozenset[str]:
    """The names a dataset's declared ``fields`` step gives to study data."""
    names = {
        str(step["name"])
        for step in definition.get("fields") or []
        if isinstance(step, Mapping) and isinstance(step.get("name"), str)
    }
    return frozenset(names)


class GenesisService:
    """Own a contained local workspace and all durable GENESIS mutations."""

    def __init__(self, workspace: str | Path):
        self.workspace = Path(workspace).expanduser().resolve()
        # Read the mode before creating anything: a refused open leaves the
        # workspace exactly as the researcher left it.
        durability = _workspace_durability(self.workspace)
        self.initialize()
        internal = self.workspace / ".genesis"
        self.persistence = PersistenceCoordinator(
            internal / "genesis.db", internal / "objects", durability=durability
        )
        self._extensions: ExtensionRegistry | None = None
        self._extension_store = internal / "extensions.json"
        self._load_extensions()
        self._workflow_registry = WorkflowRegistry(_workflows_root())
        self._elicitation_store = ElicitationSessionStore(internal / "elicitation-sessions.json")
        self._elicitation_engine = ElicitationEngine(
            self._workflow_registry, self._elicitation_store
        )
        self._elicitation_assistant = ElicitationAssistant()
        self._patch_preview = PatchPreviewService(self)
        self.last_outcome_engine = "python"
        # A run's dataset tables, kept while its evidence is unchanged; see
        # run_datasets. Small and least-recently-used: a page view needs one run.
        self._dataset_table_cache: OrderedDict[
            tuple[Any, ...], tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]
        ] = OrderedDict()
        # Runs executing in this process. A run is executed by one caller at a
        # time; a second concurrent call is refused rather than duplicating the
        # run's work and provider spend.
        self._executing_runs: set[str] = set()
        self._executing_lock = threading.Lock()
        # The build directory the import in progress created. Cleared when that
        # import commits; deleted if it is refused, so GET /builds does not list it.
        self._import_build_dir: Path | None = None
        # Who holds a run's execution lease: unique to this service instance.
        self._lease_owner = f"{socket.gethostname()}:{os.getpid()}:{uuid.uuid4().hex[:8]}"
        self._leases: dict[str, _RunLease] = {}
        # The profile store is read, modified and rewritten as a whole; concurrent
        # API requests would otherwise lose or corrupt each other's writes (M4).
        self._profiles_lock = threading.RLock()
        # Temporary files an interrupted write left behind; recent ones may belong
        # to a writer in another process, so only old ones are removed.
        self.persistence.object_store.cleanup_orphans(older_than=3600.0)
        # Opt-in trail of what runs did (never what they saw); see _log_event.
        self._log_path: Path | None = None
        self._log_lock = threading.Lock()
        if os.environ.get("GENESIS_LOG") == "1":
            self._log_path = internal / "logs" / "genesis.log"
            self._log_path.parent.mkdir(parents=True, exist_ok=True)

    def _log_event(self, event: str, **fields: Any) -> None:
        """Append one JSON line to the operational log, when enabled.

        Errors are reduced to GENESIS's own words: a provider's body can echo the
        prompt. Writing the log must never change what a run does.
        """
        if self._log_path is None:
            return
        if "error" in fields and not str(fields["error"]).startswith("RUN_PAUSE_NOT_RECORDED"):
            # A pause that could not be recorded is GENESIS's own text, not a
            # provider body, and the log carries the same reason as the record.
            fields["error"] = _own_words(str(fields["error"]))
        elif "error" in fields:
            fields["error"] = str(fields["error"])[:300]
        record = {"at": datetime.now(UTC).isoformat(), "event": event, **fields}
        try:
            with self._log_lock, self._log_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, default=str) + "\n")
        except Exception:  # noqa: BLE001 - the log is operational metadata only
            return

    def register_extension(
        self,
        extension_id: str,
        factory: Any,
        *,
        version: str = "1.0.0",
        genesis_range: str = ">=0.1.0",
        schema_range: str = ">=1.0",
        capabilities: tuple[str, ...] = ("extension",),
        entry_point: str = "inline:factory",
        enabled: bool = True,
    ) -> dict[str, Any]:
        """Register a trusted workspace extension (AW-07).

        The integrity hash covers the held module code, not just the declared
        entry-point name, so implementation changes invalidate the hash and are
        rejected on reload.
        """
        if self._extensions is None:
            self._extensions = ExtensionRegistry(genesis_version=__version__, schema_version="1.0")
        integrity_material = entry_point.encode()
        hash_method = "entrypoint-sha256"
        if entry_point != "inline:factory":
            integrity_material = self._extension_integrity_material(entry_point)
            hash_method = "module-sha256"
        manifest = ExtensionManifest(
            id=extension_id,
            version=version,
            genesis_range=genesis_range,
            schema_range=schema_range,
            capabilities=capabilities,
            entry_point=entry_point,
            integrity_hash=hashlib.sha256(integrity_material).hexdigest(),
        )
        try:
            self._extensions.register(
                manifest, factory, enabled=enabled, integrity_material=integrity_material
            )
        except (PermissionError, ValueError) as exc:
            raise ValueError(f"EXTENSION_REGISTRATION: {exc}") from exc
        self._save_extensions()
        return {
            "id": extension_id,
            "version": version,
            "entry_point": entry_point,
            "integrity_hash": manifest.integrity_hash,
            "hash_method": hash_method,
        }

    @staticmethod
    def _extension_integrity_material(entry_point: str) -> bytes:
        """Digest of the module file implementing the entry point."""
        import inspect

        callable_ref = _resolve_callable(entry_point)
        module = inspect.getmodule(callable_ref)
        source_file = inspect.getsourcefile(callable_ref) or getattr(module, "__file__", None)
        if not source_file:
            raise ValueError(
                f"EXTENSION_REGISTRATION: cannot locate module code for '{entry_point}'"
            )
        return entry_point.encode() + b"\0" + Path(source_file).read_bytes()

    def _save_extensions(self) -> None:
        if self._extensions is None:
            return
        records = [
            {
                "id": manifest.id,
                "version": manifest.version,
                "entry_point": manifest.entry_point,
                "capabilities": list(manifest.capabilities),
                "integrity_hash": manifest.integrity_hash,
                "genesis_range": manifest.genesis_range,
                "schema_range": manifest.schema_range,
            }
            for manifest in self._extensions.manifests()
        ]
        # Written beside and swapped in, never truncated in place. The reader
        # treats unparseable JSON as "no extensions" and returns silently, so a
        # crash mid-write would have dropped every registered extension on the
        # next start with nothing to say it happened.
        staging = self._extension_store.with_name(f".{self._extension_store.name}.tmp")
        staging.write_text(json.dumps(records, indent=2, sort_keys=True) + "\n")
        os.replace(staging, self._extension_store)

    def _load_extensions(self) -> None:
        """Restore resolvable (module:attribute) extensions across restarts.

        Registration records are re-verified: the recorded integrity hash must
        still match the module code, and the recorded compatibility ranges are
        retained.
        """
        if not self._extension_store.is_file():
            return
        try:
            records = json.loads(self._extension_store.read_text())
        except (OSError, json.JSONDecodeError):
            return
        if not isinstance(records, list):
            return
        for record in records:
            if not isinstance(record, dict) or not record.get("entry_point"):
                continue
            entry_point = str(record["entry_point"])
            if entry_point == "inline:factory" or ":" not in entry_point:
                continue
            try:
                material = self._extension_integrity_material(entry_point)
            except ValueError:
                continue
            if str(record.get("integrity_hash", "")) and hashlib.sha256(
                material
            ).hexdigest() != str(record["integrity_hash"]):
                continue
            try:
                factory = _resolve_callable(entry_point)
            except ValueError:
                continue
            try:
                self.register_extension(
                    str(record["id"]),
                    factory,
                    version=str(record.get("version", "1.0.0")),
                    genesis_range=str(record.get("genesis_range", ">=0.1.0")),
                    schema_range=str(record.get("schema_range", ">=1.0")),
                    capabilities=tuple(record.get("capabilities", ("extension",))),
                    entry_point=entry_point,
                )
            except ValueError:
                continue

    def list_extensions(self) -> list[dict[str, Any]]:
        if self._extensions is None:
            return []
        return [
            {
                "id": manifest.id,
                "version": manifest.version,
                "capabilities": list(manifest.capabilities),
            }
            for manifest in self._extensions.manifests()
        ]

    def initialize(self) -> dict[str, str]:
        self.workspace.mkdir(parents=True, exist_ok=True)
        for relative in (
            ".genesis",
            ".genesis/packages",
            "studies",
            "builds",
            "exports",
            "checkpoints",
        ):
            (self.workspace / relative).mkdir(exist_ok=True)
        return {"path": str(self.workspace), "status": "initialized"}

    def resolve_path(self, value: str | Path) -> Path:
        candidate = Path(value).expanduser()
        resolved = (candidate if candidate.is_absolute() else self.workspace / candidate).resolve()
        if not resolved.is_relative_to(self.workspace):
            raise ValueError(f"WORKSPACE_CONTAINMENT: path escapes workspace: {value}")
        return resolved

    def create_study(self, payload: dict[str, Any]) -> dict[str, Any]:
        return self.persistence.create_study(payload)

    def get_study(self, study_id: str) -> dict[str, Any]:
        return self.persistence.get_study(study_id)

    def list_studies(self) -> list[dict[str, Any]]:
        return self.persistence.list_studies()

    def create_package(self, payload: dict[str, Any]) -> dict[str, Any]:
        package_id = payload.get("id")
        # The id names the package's file. Checked only for workspace
        # containment, "../model-profiles" was accepted and written as
        # .genesis/model-profiles.json -- outside packages/, invisible to the
        # listing, and able to claim the profile store's path before any
        # profile existed -- and "a/b" failed as a 500.
        if not isinstance(package_id, str) or not _RUN_ID_SEGMENT.fullmatch(package_id):
            raise ValueError(
                f"PACKAGE_ID_INVALID: package id {package_id!r} must be a stable lowercase "
                "kebab-case identifier"
            )
        # The id is the file name plus ``.json``. Past 250 characters that name
        # exceeds the filesystem limit, and ``path.exists()`` raised
        # ``File name too long``, reported as an internal fault.
        if len(package_id) > 250:
            raise ValueError("PACKAGE_ID_INVALID: package id must be at most 250 characters")
        path = self.resolve_path(Path(".genesis/packages") / f"{package_id}.json")
        if path.exists():
            raise ValueError(f"ALREADY_EXISTS: package '{package_id}' already exists")
        record = {**payload, "id": package_id, "version": 0}
        descriptor, temporary = tempfile.mkstemp(prefix=".package-", dir=path.parent)
        try:
            with os.fdopen(descriptor, "w") as stream:
                json.dump(record, stream, sort_keys=True)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, path)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)
        return record

    def list_packages(self) -> list[dict[str, Any]]:
        root = self.workspace / ".genesis" / "packages"
        return [json.loads(path.read_text()) for path in sorted(root.glob("*.json"))]

    def _model_profiles_path(self) -> Path:
        return self.resolve_path(".genesis/model-profiles.json")

    def _load_model_profiles(self) -> dict[str, dict[str, Any]]:
        return _read_model_profiles(self._model_profiles_path())

    def _save_model_profiles(self, profiles: Mapping[str, Mapping[str, Any]]) -> None:
        path = self._model_profiles_path()
        # A unique temporary name: one shared name let two writers interleave on
        # the same file and replace each other's half-written store (M4).
        handle, temporary = tempfile.mkstemp(
            prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
        )
        try:
            with os.fdopen(handle, "w") as stream:
                stream.write(json.dumps(dict(profiles), indent=2, sort_keys=True) + "\n")
            # A profile may hold a pasted API key, so the file is owner-only rather
            # than whatever the umask allows.
            os.chmod(temporary, stat.S_IRUSR | stat.S_IWUSR)
            os.replace(temporary, path)
        except BaseException:
            Path(temporary).unlink(missing_ok=True)
            raise

    @staticmethod
    def _validate_model_profile(payload: Mapping[str, Any]) -> dict[str, Any]:
        profile_id = payload.get("id")
        if not isinstance(profile_id, str) or not re.fullmatch(
            r"[a-z][a-z0-9]*(?:-[a-z0-9]+)*", profile_id
        ):
            raise ValueError("INVALID_ID: model profile id must be a stable lowercase identifier")
        provider_kind = payload.get("provider")
        if provider_kind == "answer-pool":
            # A local pool has no endpoint and no credential; what it needs is a
            # pool to draw from and a seed, so the run is reproducible.
            pool = payload.get("pool")
            if not isinstance(pool, str) or not pool.strip():
                raise ValueError("ANSWER_POOL: pool must be a workspace-relative path")
            model = payload.get("model")
            if not isinstance(model, str) or not model.strip():
                raise ValueError("MODEL_NAME: model must be a non-empty string")
            echo = payload.get("echo", {})
            if not isinstance(echo, dict) or not all(
                isinstance(k, str) and isinstance(v, str) for k, v in echo.items()
            ):
                raise ValueError("ANSWER_POOL: echo must map field names to patterns")
            for name, pattern in echo.items():
                try:
                    compiled = re.compile(pattern)
                except re.error as exc:
                    raise ValueError(
                        f"ANSWER_POOL: echo pattern for '{name}' is invalid: {exc}"
                    ) from exc
                if compiled.groups < 1:
                    raise ValueError(
                        f"ANSWER_POOL: echo pattern for '{name}' needs a capture group"
                    )
            seed = payload.get("seed", 0)
            if isinstance(seed, bool) or not isinstance(seed, int):
                raise ValueError("ANSWER_POOL: seed must be an integer")
            parameters = payload.get("parameters", {})
            if not isinstance(parameters, dict):
                raise ValueError("MODEL_PARAMETERS: parameters must be an object")
            return {
                "id": profile_id,
                "provider": "answer-pool",
                "model": model.strip(),
                "pool": pool.strip(),
                "seed": seed,
                "echo": dict(echo),
                "parameters": dict(parameters),
                **_operational_profile_fields(payload, supports_retries=False),
                "version": int(payload.get("version", 1)),
            }
        if provider_kind != "openai-compatible":
            raise ValueError("MODEL_PROVIDER: only openai-compatible is supported")
        base_url = payload.get("base_url")
        parsed = urlparse(str(base_url))
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise ValueError("MODEL_URL: base_url must be an HTTP(S) URL")
        model = payload.get("model")
        if not isinstance(model, str) or not model.strip():
            raise ValueError("MODEL_NAME: model must be a non-empty string")
        api_key_env = payload.get("api_key_env")
        if not isinstance(api_key_env, str) or not re.fullmatch(r"[A-Z][A-Z0-9_]*", api_key_env):
            raise ValueError("MODEL_CREDENTIAL: api_key_env must be an uppercase environment name")
        api_key = payload.get("api_key")
        if api_key is not None and (not isinstance(api_key, str) or not api_key.strip()):
            raise ValueError("MODEL_CREDENTIAL: api_key must be a non-empty string")
        if api_key is not None:
            api_key = api_key.strip()
            if not key_is_printable_ascii(api_key):
                raise ValueError(
                    f"MODEL_CREDENTIAL: api_key for profile '{profile_id}' contains control "
                    "anything but printable ASCII; paste the key again"
                )
        parameters = payload.get("parameters", {})
        if not isinstance(parameters, dict):
            raise ValueError("MODEL_PARAMETERS: parameters must be an object")
        timeout = payload.get("timeout", 60)
        if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or timeout <= 0:
            raise ValueError("MODEL_TIMEOUT: timeout must be positive")
        stored: dict[str, Any] = {
            "id": profile_id,
            "provider": "openai-compatible",
            "base_url": str(base_url).rstrip("/"),
            "model": model.strip(),
            "api_key_env": api_key_env,
            "parameters": dict(parameters),
            "timeout": timeout,
            **_operational_profile_fields(payload, supports_retries=True),
            "version": int(payload.get("version", 1)),
        }
        if api_key is not None:
            stored["api_key"] = api_key
        return stored

    @staticmethod
    def _runtime_profile_id(model_id: str, compiled: Mapping[str, Any]) -> str:
        """The id of the local profile a compiled model runs on.

        endpoint_ref is documented as a name resolved from local configuration;
        nothing resolved it, so a model bound to a named profile ran on whatever
        profile shared its id. This is the one rule: ``_runtime_profile``, the
        concurrency lookup and the override check all take it.
        """
        named = str(compiled.get("endpoint_ref") or "")
        if not named or "://" in named:
            return model_id
        return named

    def _runtime_profile(self, model_id: str, compiled: Mapping[str, Any]) -> dict[str, Any]:
        """The local profile a compiled model runs on: its endpoint_ref, else its id.

        A name with no profile is refused rather than falling back, since falling
        back is exactly what went unnoticed.
        """
        named = str(compiled.get("endpoint_ref") or "")
        profile_id = self._runtime_profile_id(model_id, compiled)
        try:
            return self._full_model_profile(profile_id)
        except KeyError as exc:
            if not named or "://" in named:
                raise
            raise ValueError(
                f"MODEL_PROFILE: model '{model_id}' is bound to endpoint_ref '{named}', "
                "but no local model profile has that id"
            ) from exc

    def _model_profile_warnings(
        self,
        models: Iterable[Mapping[str, Any]],
        processes: Iterable[Mapping[str, Any]],
    ) -> list[dict[str, Any]]:
        """Warn about called package models whose local profile does not exist.

        The workspace's store is read with the service's own loader, so a
        store that cannot be read adds nothing here.
        """
        try:
            profiles = self._load_model_profiles()
        except Exception:  # noqa: BLE001 - refusing an unreadable store is the run's preflight
            return []
        return model_profile_warnings(profiles, models, processes)

    def _used_model_profiles(
        self, run: Mapping[str, Any], executor_overrides: Mapping[str, Any] | None
    ) -> tuple[str, list[dict[str, Any]]]:
        """The build hash and compiled profiles of the models the run will call.

        Only models bound by processes the run will actually dispatch to a
        provider -- the same set the executors are built for. A process whose
        executor is supplied directly calls no profile, so it needs none.
        """
        build_ref = run.get("build") or run.get("build_path")
        if not build_ref:
            return "", []
        build_path = self.resolve_path(build_ref)
        profiles_path = build_path / "model_profiles.json"
        processes_path = build_path / "processes.json"
        if not profiles_path.is_file() or not processes_path.is_file():
            return "", []
        overridden = set(executor_overrides or {})
        used = {
            str(binding.get("model_profile"))
            for process in json.loads(processes_path.read_text())
            if isinstance(process, dict) and str(process.get("id")) not in overridden
            for binding in [process.get("executor")]
            if isinstance(binding, dict) and isinstance(binding.get("model_profile"), str)
        }
        if not used:
            return "", []
        build_hash = str(
            json.loads((build_path / "build_manifest.json").read_text()).get("build_hash", "")
        )
        return build_hash, [
            compiled
            for compiled in json.loads(profiles_path.read_text())
            if isinstance(compiled, dict)
            and str(compiled.get("id")) in used
            and str(compiled.get("provider") or "") in SUPPORTED_MODEL_PROVIDERS
        ]

    def _missing_credentials(
        self, run: Mapping[str, Any], executor_overrides: Mapping[str, Any] | None = None
    ) -> list[tuple[str, str]]:
        """Sorted (profile id, api_key_env) of called profiles with no credential."""
        # Looked up on the module name: tests substitute fakes that hold no key.
        available = getattr(OpenAICompatibleProvider, "credential_available", None)
        if available is None:
            return []
        missing = []
        for compiled in self._used_model_profiles(run, executor_overrides)[1]:
            if compiled["provider"] != "openai-compatible":
                continue
            try:
                profile = self._runtime_profile(str(compiled["id"]), compiled)
            except (ValueError, NotFoundError):
                continue  # an unresolvable profile is the drift check's to report
            if not available(profile.get("api_key"), str(profile.get("api_key_env") or "")):
                missing.append((str(compiled["id"]), str(profile.get("api_key_env") or "")))
        return sorted(missing)

    def _check_model_profiles_current(
        self, run: Mapping[str, Any], executor_overrides: Mapping[str, Any] | None = None
    ) -> None:
        """Preflight: each model the run will call resolves to an undrifted profile
        and has a credential to call it with."""
        build_hash, used = self._used_model_profiles(run, executor_overrides)
        for compiled in used:
            model_id = str(compiled["id"])
            _check_profile_drift(
                model_id, self._runtime_profile(model_id, compiled), compiled, build_hash
            )
        self._refuse_missing_credentials(self._missing_credentials(run, executor_overrides))

    @staticmethod
    def _refuse_missing_credentials(missing: list[tuple[str, str]]) -> None:
        if missing:
            ids = ", ".join(sorted({profile for profile, _ in missing}))
            envs = ", ".join(sorted({env for _, env in missing}))
            raise ValueError(
                f"PROVIDER_CREDENTIAL: credential unavailable for model profile(s) {ids}; "
                f"set {envs} or store an api_key on the model profile"
            )

    def _full_model_profile(self, profile_id: str) -> dict[str, Any]:
        """Stored record including any pasted api_key (never exposed to reads)."""
        profile = self._load_model_profiles().get(profile_id)
        if profile is None:
            raise NotFoundError(profile_id)
        return dict(profile)

    @staticmethod
    def _public_model_profile(profile: Mapping[str, Any]) -> dict[str, Any]:
        return {key: value for key, value in profile.items() if key != "api_key"}

    def list_model_profiles(self) -> list[dict[str, Any]]:
        profiles = self._load_model_profiles()
        return [self._public_model_profile(profiles[key]) for key in sorted(profiles)]

    def get_model_profile(self, profile_id: str) -> dict[str, Any]:
        self._validate_specification_id(profile_id)
        profile = self._load_model_profiles().get(profile_id)
        if profile is None:
            raise NotFoundError(profile_id)
        return self._public_model_profile(profile)

    def create_model_profile(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        _refuse_unknown_profile_fields(payload)
        profile = self._validate_model_profile(payload)
        with self._profiles_lock:
            profiles = self._load_model_profiles()
            if profile["id"] in profiles:
                raise ValueError(f"ALREADY_EXISTS: model profile '{profile['id']}' already exists")
            profiles[profile["id"]] = profile
            self._save_model_profiles(profiles)
        return self._public_model_profile(profile)

    def update_model_profile(
        self, profile_id: str, payload: Mapping[str, Any], expected_version: int
    ) -> dict[str, Any]:
        _refuse_unknown_profile_fields(payload)
        with self._profiles_lock:
            profiles = self._load_model_profiles()
            current = profiles.get(profile_id)
            if current is None:
                raise NotFoundError(profile_id)
            if current.get("version") != expected_version:
                raise ValueError(
                    f"EXPECTED_VERSION: expected {expected_version}, found {current.get('version')}"
                )
            candidate = {
                **current,
                **dict(payload),
                "id": profile_id,
                "version": expected_version + 1,
            }
            # A stored key belongs to the endpoint it was stored for.
            if "api_key" not in payload and _origin(candidate.get("base_url")) != _origin(
                current.get("base_url")
            ):
                candidate.pop("api_key", None)
            profile = self._validate_model_profile(candidate)
            profiles[profile_id] = profile
            self._save_model_profiles(profiles)
        return self._public_model_profile(profile)

    def model_profile_status(self, profile_id: str) -> dict[str, Any]:
        profile = self._full_model_profile(profile_id)
        if profile.get("provider") == "answer-pool":
            # A local pool needs no credential; reporting a missing one, or failing
            # on the absent credential fields, misdescribed a valid profile (M14).
            return {"id": profile_id, "credential_present": True, "credential_required": False}
        return {
            "id": profile_id,
            "credential_present": bool(
                profile.get("api_key") or os.environ.get(str(profile.get("api_key_env") or ""))
            ),
            "credential_required": True,
        }

    def test_model_profile(self, profile_id: str, prompt: str = "Reply with OK.") -> dict[str, Any]:
        profile = self._full_model_profile(profile_id)
        if profile.get("provider") == "answer-pool":
            pooled = self._answer_pool_provider(profile).generate(
                ProviderRequest(model=str(profile["model"]), prompt=prompt, parameters={})
            )
            return {
                "id": profile_id,
                "provider": pooled.provider,
                "model": pooled.model,
                "request_id": pooled.request_id,
                "text": pooled.text,
                "usage": pooled.usage,
            }
        provider = OpenAICompatibleProvider(
            base_url=str(profile["base_url"]),
            model=str(profile["model"]),
            api_key_env=str(profile["api_key_env"]),
            api_key=profile.get("api_key"),
            timeout=float(profile["timeout"]),
            # A connectivity check reports what the provider says now; retrying
            # would hold the request open behind a busy provider's Retry-After.
            max_retries=0,
        )
        response = provider.generate(
            ProviderRequest(
                model=str(profile["model"]),
                prompt=prompt,
                parameters=dict(profile.get("parameters", {})),
            )
        )
        return {
            "id": profile_id,
            "provider": response.provider,
            "model": response.model,
            "request_id": response.request_id,
            "text": response.text,
            "usage": response.usage,
        }

    @staticmethod
    def _validate_specification_id(value: Any) -> str:
        if not isinstance(value, str) or not re.fullmatch(r"[a-z][a-z0-9]*(?:-[a-z0-9]+)*", value):
            raise ValueError("INVALID_ID: specification id must be a stable lowercase identifier")
        # Longer than this, the id is a directory name the filesystem rejects,
        # and that OSError was reported as an internal fault.
        if len(value) > 250:
            raise ValueError("INVALID_ID: specification id must be at most 250 characters")
        return value

    def _specification_exists(self, specification_id: str) -> bool:
        return (self._specification_dir(specification_id) / "metadata.json").is_file()

    def _current_form_payload(self, directory: Path, specification_id: str) -> dict[str, Any]:
        loaded = StudyCompiler(directory, stored=True)._load()  # raises on invalid
        return self._form_from_package(loaded, directory, specification_id)

    def _snapshot_package(self, directory: Path) -> str:
        """Persist the exact package files as one immutable, content-addressed bundle."""
        excluded = {"metadata.json", "checklist.json"}
        files: dict[str, str] = {}
        if directory.is_dir():
            for path in sorted(directory.rglob("*")):
                if not path.is_file() or path.name in excluded:
                    continue
                relative = path.relative_to(directory).as_posix()
                try:
                    files[relative] = path.read_text(encoding="utf-8")
                except UnicodeDecodeError:
                    files[relative] = "base64:" + base64.b64encode(path.read_bytes()).decode()
        bundle = json.dumps({"files": files}, sort_keys=True).encode()
        reference = self.persistence.object_store.put(
            bundle, "application/vnd.genesis.snapshot+json"
        )
        return reference.digest

    def get_package_snapshot(self, specification_id: str, version: int) -> dict[str, Any]:
        """Retrieve the immutable snapshot of an earlier accepted package version."""
        versions = self.persistence.list_package_versions(specification_id)
        for item in versions:
            if int(item["version"]) != int(version):
                continue
            digest = str(item.get("snapshot_digest", ""))
            if not digest:
                raise ValueError(
                    f"SNAPSHOT_MISSING: version {version} of '{specification_id}' "
                    "has no recorded snapshot"
                )
            payload = self.persistence.object_store.root / digest[:2] / digest[2:]
            if not payload.is_file():
                raise ValueError(f"SNAPSHOT_MISSING: snapshot object '{digest}' is absent")
            bundle = json.loads(payload.read_bytes())
            return {
                "specification_id": specification_id,
                "version": int(version),
                "content_hash": item.get("content_hash"),
                "snapshot_digest": digest,
                "files": bundle.get("files", {}),
            }
        raise NotFoundError(f"{specification_id} version {version}")

    def _specification_dir(self, specification_id: str) -> Path:
        self._validate_specification_id(specification_id)
        return self.resolve_path(Path(".genesis/specifications") / specification_id)

    @staticmethod
    def _canonical_specification(payload: dict[str, Any]) -> dict[str, dict[str, Any]]:
        study_id = payload["id"]
        unsupported = sorted(set(payload) - _FORM_FIELDS)
        if unsupported:
            raise ValueError(f"INVALID_FIELD: unsupported form field(s): {', '.join(unsupported)}")
        theory_block = _validated_block(payload, "theory", _THEORY_BLOCK_FIELDS)
        domain_block = _validated_block(payload, "domain", _DOMAIN_BLOCK_FIELDS)
        protocol_block = _validated_block(payload, "protocol", _PROTOCOL_BLOCK_FIELDS)
        extensions = payload.get("extensions") or {}

        def pick(source: dict[str, Any], name: str, default: Any) -> Any:
            return source.get(name, payload.get(name, default))

        def artifact(**fields: Any) -> dict[str, Any]:
            value: dict[str, Any] = {"schema_version": "1.0", "study_id": study_id}
            if extensions:
                value["extensions"] = dict(extensions)
            value.update({name: item for name, item in fields.items() if item is not None})
            return value

        return {
            "study": artifact(
                title=payload.get("title", study_id),
                description=payload.get("description"),
                owners=payload.get("owners", []),
                source_citations=payload.get("source_citations", []),
                artifact_refs=payload.get("artifact_refs", []),
                package_compatibility=payload.get("package_compatibility"),
                origin=payload.get("origin"),
                approval=payload.get("approval"),
            ),
            "openness": artifact(processes=payload.get("processes", [])),
            "theory": artifact(
                theory_family=pick(theory_block, "theory_family", "exploratory"),
                constructs=pick(theory_block, "constructs", []),
                process_mappings=pick(theory_block, "process_mappings", []),
                relations=pick(theory_block, "relations", []),
                feedback=pick(theory_block, "feedback", []),
                delays=pick(theory_block, "delays", []),
                observables=pick(theory_block, "observables", []),
            ),
            "domain": artifact(
                actors=pick(domain_block, "actors", []),
                attributes=pick(domain_block, "attributes", []),
                states=pick(domain_block, "states", []),
                artifacts=pick(domain_block, "artifacts", []),
                mechanisms=pick(domain_block, "mechanisms", []),
                institutions=pick(domain_block, "institutions", []),
                # A package that declares no initialization keeps none: the
                # artifact writer drops a None, while a declared {} is written.
                initialization=pick(domain_block, "initialization", None),
                visibility=pick(domain_block, "visibility", []),
                availability=pick(domain_block, "availability", []),
                updates=pick(domain_block, "updates", []),
                persistence=pick(domain_block, "persistence", []),
            ),
            "protocol": artifact(
                time_model=pick(protocol_block, "time_model", {"type": "rounds"}),
                termination=pick(protocol_block, "termination", []),
                conditions=pick(protocol_block, "conditions", []),
                factors=pick(protocol_block, "factors", []),
                matching=pick(protocol_block, "matching", {}),
                random_streams=pick(protocol_block, "random_streams", []),
            ),
            "outcomes": artifact(
                outcomes=payload.get("outcomes", []),
                datasets=payload.get("datasets", []),
                traces=payload.get("traces", []),
            ),
            "models": artifact(models=payload.get("models", [])),
        }

    @staticmethod
    def _write_yaml(path: Path, value: dict[str, Any]) -> None:
        path.write_text(yaml.safe_dump(value, sort_keys=False))

    def _write_specification_files(self, directory: Path, payload: dict[str, Any]) -> None:
        # Validate and serialize the entire candidate before touching live files.
        prompts = payload.get("prompts", {})
        if not isinstance(prompts, dict):
            raise ValueError("PROMPTS: prompts must be an object")
        for prompt_id, content in prompts.items():
            self._validate_specification_id(prompt_id)
            if not isinstance(content, str) or not content.strip():
                raise ValueError(f"PROMPT_CONTENT: prompt '{prompt_id}' must be non-empty text")
        schemas = payload.get("schemas", {})
        self._validate_schema_files(schemas)
        canonical = self._canonical_specification(payload)
        for value in canonical.values():
            yaml.safe_dump(value, sort_keys=False)
        for content in schemas.values():
            json.dumps(content)
        directory.mkdir(parents=True, exist_ok=True)
        for name, value in canonical.items():
            path = directory / f"{name}.yaml"
            if path.is_file():
                # Load strips the keys the compiler refuses; a save must not erase them.
                try:
                    on_disk = yaml.safe_load(path.read_text())
                except yaml.YAMLError:
                    on_disk = None
                if isinstance(on_disk, Mapping):
                    value = carry_unread(name, on_disk, value)
            self._write_yaml(path, value)
        if "prompts" in payload and (directory / "prompts").exists():
            for existing in (directory / "prompts").glob("*.txt"):
                if existing.stem not in prompts:
                    existing.unlink()
        if prompts:
            if not isinstance(prompts, dict):
                raise ValueError("PROMPTS: prompts must be an object")
            prompt_dir = directory / "prompts"
            prompt_dir.mkdir(exist_ok=True)
            for prompt_id, content in prompts.items():
                self._validate_specification_id(prompt_id)
                if not isinstance(content, str) or not content.strip():
                    raise ValueError(f"PROMPT_CONTENT: prompt '{prompt_id}' must be non-empty text")
                (prompt_dir / f"{prompt_id}.txt").write_text(content)
        if "schemas" in payload:
            schema_dir = directory / "schemas"
            schema_dir.mkdir(exist_ok=True)
            for existing in schema_dir.iterdir():
                if existing.is_file() and existing.suffix in {".json", ".yaml", ".yml"}:
                    if existing.stem not in schemas or existing.suffix != ".json":
                        existing.unlink()
            for schema_id, content in schemas.items():
                (schema_dir / f"{schema_id}.json").write_text(json.dumps(content, indent=2))

    @staticmethod
    def _validate_schema_files(schemas: Any) -> None:
        """Metaschema-validate package schemas at write time (SCH-001/006).

        Boolean and empty schemas are valid under the package dialect; any
        other malformed declaration fails here with the typed schema code.
        """
        if not isinstance(schemas, dict):
            raise ValueError("SCHEMA_INVALID: schemas must map IDs to JSON Schema objects")
        for schema_id, content in schemas.items():
            GenesisService._validate_specification_id(schema_id)
            if not isinstance(content, (dict, bool)):
                raise ValueError(f"SCHEMA_INVALID: '{schema_id}' must be a schema object")
        try:
            PackageSchemaCatalog(schemas)
        except SchemaValidationError as exc:
            raise ValueError(f"SCHEMA_INVALID: {exc.code}: {exc}") from exc

    @contextmanager
    def _package_transaction(
        self, specification_id: str, *, guard: Callable[[], None] | None = None
    ) -> Iterator[None]:
        """Restore files and registry rows if a package edit fails.

        ``guard`` runs once under the lock, before the backup is taken and before
        any write, so a refusal from it leaves the directory exactly as its
        caller found it (including an edit the guard itself made). A caller
        without a guard gets the copy-yield-restore transaction as before.
        """
        directory = self._specification_dir(specification_id)
        directory.parent.mkdir(parents=True, exist_ok=True)
        with (
            self.persistence._lock,
            tempfile.TemporaryDirectory(prefix=".package-edit-", dir=directory.parent) as temporary,
        ):
            if guard is not None:
                guard()
            backup = Path(temporary) / "before"
            if directory.exists():
                shutil.copytree(directory, backup, symlinks=True)
            try:
                with self.persistence._write_unit("package_edit"):
                    yield
            except Exception:
                if directory.exists():
                    directory.rename(Path(temporary) / "failed")
                if backup.exists():
                    backup.rename(directory)
                raise

    def _approval_code_guard(self, specification_id: str, expected: str) -> None:
        """Refuse an approval whose live ``code/`` changed after the preview."""
        live = code_digest(self._specification_dir(specification_id) / "code")
        if live != expected:
            raise ValueError(
                "PATCH_BASE_STALE: the package code changed after the preview was generated; "
                "regenerate the preview before approving"
            )

    def _write_approved_code(self, specification_id: str, operations: Iterable[Any]) -> None:
        """Write the re-checked preview's code operations into the live ``code/``."""
        code_dir = self._specification_dir(specification_id) / "code"
        for operation in operations:
            name = code_file_name(str(operation.path))
            if name is None:
                raise ValueError(
                    f"PATCH_PATH_FORBIDDEN: operation path '{operation.path}' is not package code"
                )
            target = code_dir / name
            if str(operation.op) == "remove":
                target.unlink(missing_ok=True)
            else:
                code_dir.mkdir(parents=True, exist_ok=True)
                target.write_bytes(str(operation.value).encode("utf-8"))

    def create_specification(self, payload: dict[str, Any]) -> dict[str, Any]:
        specification_id = self._validate_specification_id(payload.get("id"))
        with self._package_transaction(specification_id):
            return self._create_specification(payload)

    def _create_specification(
        self,
        payload: dict[str, Any],
        *,
        provenance: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        specification_id = self._validate_specification_id(payload.get("id"))
        directory = self._specification_dir(specification_id)
        if directory.exists():
            raise ValueError(f"ALREADY_EXISTS: specification '{specification_id}' already exists")
        self._write_specification_files(directory, payload)
        metadata = {
            "id": specification_id,
            "title": payload.get("title", specification_id),
            "description": payload.get("description"),
            "version": 1,
            "status": "draft",
            "form": dict(payload),
        }
        if provenance is not None:
            metadata["provenance"] = dict(provenance)
        (directory / "metadata.json").write_text(json.dumps(metadata, indent=2, sort_keys=True))
        persist_checklist(directory, checklist_record(directory))
        metadata["snapshot_digest"] = self._snapshot_package(directory)
        self.persistence.record_package_version(
            specification_id, 1, self._package_content_hash(directory), None, "draft", metadata
        )
        return metadata

    def get_specification(self, specification_id: str) -> dict[str, Any]:
        directory = self._specification_dir(specification_id)
        metadata_path = directory / "metadata.json"
        if not metadata_path.is_file():
            raise NotFoundError(specification_id)
        metadata = json.loads(metadata_path.read_text())
        if not isinstance(metadata, dict):
            raise ValueError("SPECIFICATION_METADATA: metadata must be an object")
        metadata["files"] = {
            path.name: path.read_text() for path in sorted(directory.glob("*.yaml"))
        }
        return metadata

    @staticmethod
    def _metadata_for_storage(metadata: Mapping[str, Any]) -> dict[str, Any]:
        """Remove the read-only YAML projection before persisting metadata."""

        return {key: value for key, value in metadata.items() if key != "files"}

    def list_specifications(self) -> list[dict[str, Any]]:
        root = self.workspace / ".genesis/specifications"
        return [json.loads(path.read_text()) for path in sorted(root.glob("*/metadata.json"))]

    def update_specification(
        self, specification_id: str, payload: dict[str, Any], expected_version: int
    ) -> dict[str, Any]:
        with self._package_transaction(specification_id):
            return self._update_specification(specification_id, payload, expected_version)

    def drop_unread_declarations(
        self, specification_id: str, expected_version: int
    ) -> dict[str, Any]:
        """Save a draft without the keys the compiler refuses; ``removed`` lists them."""
        with self._package_transaction(specification_id):
            current = self.get_specification(specification_id)
            if current["version"] != expected_version:
                raise ValueError(
                    f"EXPECTED_VERSION: expected {expected_version}, found {current['version']}"
                )
            directory = self._specification_dir(specification_id)
            removed: list[dict[str, Any]] = []
            for name in ("protocol", "theory"):
                path = directory / f"{name}.yaml"
                document = yaml.safe_load(path.read_text()) if path.is_file() else None
                if isinstance(document, Mapping):
                    document, gone = drop_unread(name, document)
                    if gone:
                        # Written before the save, so the save has nothing to carry back.
                        self._write_yaml(path, document)
                        removed += gone
            if not removed:
                return {**current, "removed": []}
            # `matching` is read from the form too, and a save rewrites the files from it.
            form = dict(current.get("form", {}))
            if isinstance(form.get("protocol"), Mapping):
                form["protocol"] = drop_unread("protocol", form["protocol"])[0]
            if isinstance(form.get("theory"), Mapping):
                form["theory"] = drop_unread("theory", form["theory"])[0]
            if "matching" in form:
                form["matching"] = drop_unread("protocol", {"matching": form["matching"]})[0][
                    "matching"
                ]
            saved = self._update_specification(specification_id, form, expected_version)
            return {**saved, "removed": removed}

    def _update_specification(
        self, specification_id: str, payload: dict[str, Any], expected_version: int
    ) -> dict[str, Any]:
        current = self.get_specification(specification_id)
        if current["version"] != expected_version:
            raise ValueError(
                f"EXPECTED_VERSION: expected {expected_version}, found {current['version']}"
            )
        if payload.get("id", specification_id) != specification_id:
            raise ValueError("SPECIFICATION_ID: id cannot change during an edit")
        payload = {**current.get("form", {}), **payload, "id": specification_id}
        directory = self._specification_dir(specification_id)
        self._write_specification_files(directory, payload)
        updated = {
            **current,
            "title": payload.get("title", specification_id),
            "description": payload.get("description"),
            "version": current["version"] + 1,
            "status": "draft",
            "form": payload,
        }
        updated.pop("approved_version", None)
        updated.pop("approved_by", None)
        (directory / "metadata.json").write_text(
            json.dumps(self._metadata_for_storage(updated), indent=2, sort_keys=True)
        )
        # Later information may reopen earlier items: re-evaluate rules.
        persist_checklist(directory, checklist_record(directory))
        # Editing an approved package creates a new draft with parent lineage (LIFE-001).
        parents = self.persistence.list_package_versions(specification_id)
        approved_parent = max(
            (int(item["version"]) for item in parents if item["status"] == "approved"),
            default=None,
        )
        updated["snapshot_digest"] = self._snapshot_package(directory)
        self.persistence.record_package_version(
            specification_id,
            int(updated["version"]),
            self._package_content_hash(directory),
            approved_parent,
            "draft",
            updated,
        )
        return updated

    def get_checklist(self, specification_id: str) -> dict[str, Any]:
        metadata = self.get_specification(specification_id)
        directory = self._specification_dir(specification_id)
        return {
            "specification_id": specification_id,
            "version": metadata["version"],
            "items": checklist_record(directory),
        }

    def update_checklist_item(
        self,
        specification_id: str,
        item_id: str,
        *,
        status: str | None = None,
        evidence: list[str] | None = None,
        confirmed_by: str | None = None,
    ) -> dict[str, Any]:
        directory = self._specification_dir(specification_id)
        if not (directory / "metadata.json").is_file():
            raise NotFoundError(specification_id)
        items = checklist_record(directory)
        for item in items:
            if str(item.get("id")) != item_id:
                continue
            if status is not None:
                if status not in {"unresolved", "partial", "complete", "not_applicable"}:
                    raise ValueError(f"CHECKLIST_STATUS: unknown status '{status}'")
                item["status"] = status
                item["manual"] = True
            if evidence is not None:
                item["evidence"] = list(evidence)
            if confirmed_by is not None:
                item["confirmed_by"] = confirmed_by
                item["researcher_confirmation"] = True
            persist_checklist(directory, items)
            return dict(item)
        raise NotFoundError(item_id)

    def refresh_checklist(self, specification_id: str) -> list[dict[str, Any]]:
        directory = self._specification_dir(specification_id)
        items = checklist_record(directory)
        for item in items:
            item.pop("manual", None)
            item.pop("confirmed_by", None)
            item["researcher_confirmation"] = False
        persist_checklist(directory, items)
        return checklist_record(directory)

    def _assistant_prompt(self, specification_id: str | None, instruction: str) -> str:
        if specification_id:
            current = json.dumps(
                self.get_specification(specification_id).get("form", {}), sort_keys=True
            )
            checklist = self.get_checklist(specification_id)["items"]
        else:
            current = "{}"
            checklist = [
                {"id": item["id"], "status": "unresolved", "question": item["question"]}
                for item in CHECKLIST_ITEMS
            ]
        lines = [
            "You are the GENESIS study-specification assistant.",
            "Checklist state (id: status | question):",
        ]
        lines.extend(
            f"- {item['id']}: {item.get('status', 'unresolved')} | {item['question']}"
            for item in checklist
        )
        lines.append("Current specification form (JSON):")
        lines.append(current)
        lines.append(f"Research instruction: {instruction}")
        lines.append(
            "Reply with only a JSON object. Allowed keys: id, title, description, owners, "
            "theory, domain, protocol, outcomes, models, processes, artifacts, prompts. "
            "id and title are required."
        )
        return "\n".join(lines)

    def draft_from_model(
        self,
        specification_id: str | None = None,
        instruction: str = "",
        profile_id: str | None = None,
    ) -> dict[str, Any]:
        """LLM-mediated elicitation: propose a draft payload without writing it (AST-006)."""
        profiles = self._load_model_profiles()
        # Drafting needs a live model; an answer-pool profile replays recorded
        # answers for runs, so it is never picked as the default assistant (M14).
        live = sorted(
            pid for pid, item in profiles.items() if item.get("provider") != "answer-pool"
        )
        if not live and profile_id is None:
            raise ValueError("MODEL_PROFILE: no model profile configured for the assistant")
        profile_id = profile_id or live[0]
        configured = profiles.get(profile_id)
        if configured is None:
            raise NotFoundError(profile_id)
        if configured.get("provider") == "answer-pool":
            raise ValueError(
                f"MODEL_PROFILE: answer-pool profile '{profile_id}' cannot act as the "
                "assistant; choose an openai-compatible profile"
            )
        provider = OpenAICompatibleProvider(
            base_url=str(configured["base_url"]),
            model=str(configured["model"]),
            api_key_env=str(configured["api_key_env"]),
            api_key=configured.get("api_key"),
            timeout=float(configured.get("timeout", 60)),
            max_retries=int(configured.get("max_retries", DEFAULT_MAX_RETRIES)),
        )
        response = provider.generate(
            ProviderRequest(
                model=str(configured["model"]),
                prompt=self._assistant_prompt(specification_id, instruction),
                parameters=dict(configured.get("parameters", {})),
            )
        )
        proposal = _parse_json_object(response.text)
        if not isinstance(proposal, dict) or not proposal.get("id") or not proposal.get("title"):
            raise ValueError("PROPOSAL_INVALID: model response must contain id and title")
        unsupported = sorted(set(proposal) - _FORM_FIELDS)
        if unsupported:
            raise ValueError(f"INVALID_FIELD: unsupported form field(s): {', '.join(unsupported)}")
        proposal = dict(proposal)
        canonical = self._canonical_specification(proposal)
        preview = {
            name: yaml.safe_dump(value, sort_keys=False) for name, value in canonical.items()
        }
        operations: list[dict[str, Any]]
        target_id = (
            specification_id if specification_id is not None else str(proposal.get("id", ""))
        )
        if target_id and self._specification_exists(target_id):
            directory = self._specification_dir(target_id)
            current_payload = self._current_form_payload(directory, target_id)
            operations = _diff_form_fields(current_payload, proposal)
            if not operations:
                operations = [{"path": "specification", "op": "set", "value": proposal}]
        else:
            operations = [{"path": "specification", "op": "set", "value": proposal}]
        patch = SpecificationPatch(
            operations=[
                SpecificationPatchOperation(
                    path=str(operation["path"]),
                    op="set",
                    value=operation.get("value"),
                )
                for operation in operations
            ],
            evidence=[],
            assumptions=[],
            unresolved_questions=[],
            affected_checklist_items=[item["id"] for item in CHECKLIST_ITEMS],
        )
        patch.validate_deterministic()
        return {
            "proposal": proposal,
            "preview": preview,
            "profile_id": profile_id,
            "patch": patch.model_dump(mode="json"),
        }

    def accept_draft(
        self,
        specification_id: str,
        proposal: dict[str, Any],
        confirmed_by: str = "researcher",
        patch: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Apply an accepted assistant proposal as a draft (researcher-confirmed).

        When ``patch`` is supplied the operations are applied field-by-field
        over the current payload (AW-02); otherwise the proposal replaces the
        whole form, preserving the established flow.
        """
        if patch is not None:
            try:
                validated = SpecificationPatch.model_validate(patch)
            except ValidationError as exc:
                raise _proposal_validation_error(exc) from exc
            validated.validate_deterministic()
            patch = validated.model_dump(mode="json")
            specification_ops = [
                operation
                for operation in patch["operations"]
                if operation["path"].startswith("specification")
            ]
        try:
            current = self.get_specification(specification_id)
        except KeyError:
            current = None
        if patch is not None and current is not None:
            directory = self._specification_dir(specification_id)
            payload = self._current_form_payload(directory, specification_id)
            proposal = _apply_field_operations(payload, specification_ops)
            proposal["id"] = self._validate_specification_id(specification_id)
            self._canonical_specification(proposal)
            metadata = self.update_specification(specification_id, proposal, current["version"])
        else:
            if not isinstance(proposal, dict) or not proposal.get("title"):
                raise ValueError("PROPOSAL_INVALID: accepted proposal requires a title")
            unsupported = sorted(set(proposal) - _FORM_FIELDS)
            if unsupported:
                raise ValueError(
                    f"INVALID_FIELD: unsupported form field(s): {', '.join(unsupported)}"
                )
            proposal = dict(proposal)
            proposal["id"] = self._validate_specification_id(specification_id)
            # Validate through the canonical mapper; nested unknown fields are rejected.
            self._canonical_specification(proposal)
            if current is None:
                metadata = self.create_specification({**proposal, "id": specification_id})
            else:
                metadata = self.update_specification(specification_id, proposal, current["version"])
        metadata["assistant_confirmed_by"] = confirmed_by
        directory = self._specification_dir(specification_id)
        history = list(metadata.get("patch_history", []))
        if patch is not None:
            history.append(
                {
                    "at": datetime.now(UTC).isoformat(),
                    "confirmed_by": str(confirmed_by),
                    "operations": patch["operations"],
                    "evidence": patch.get("evidence", []),
                    "assumptions": patch.get("assumptions", []),
                    "unresolved_questions": patch.get("unresolved_questions", []),
                }
            )
        metadata["patch_history"] = history
        (directory / "metadata.json").write_text(
            json.dumps(self._metadata_for_storage(metadata), indent=2, sort_keys=True)
        )
        return metadata

    def inspect_specification(self, specification_id: str) -> dict[str, Any]:
        metadata = self.get_specification(specification_id)
        response = (
            StudyAssistant(theory_templates=self._workflow_registry.theory_templates())
            .inspect_package(self._specification_dir(specification_id))
            .as_dict()
        )
        return {**response, "status": metadata["status"], "version": metadata["version"]}

    def approve_specification(
        self,
        specification_id: str,
        expected_version: int,
        approved_by: str,
    ) -> dict[str, Any]:
        metadata = self.get_specification(specification_id)
        if metadata["version"] != expected_version:
            raise ValueError(
                f"EXPECTED_VERSION: expected {expected_version}, found {metadata['version']}"
            )
        unresolved = []
        for item in self.get_checklist(specification_id)["items"]:
            if not item.get("required"):
                continue
            if item.get("status") not in {"complete", "not_applicable"}:
                unresolved.append(item["id"])
                continue
            if (
                item.get("manual")
                and item.get("status") == "complete"
                and not item.get("researcher_confirmation")
            ):
                unresolved.append(f"{item['id']} (unconfirmed)")
        if unresolved:
            raise ValueError(
                "SPECIFICATION_INCOMPLETE: required checklist items unresolved: "
                + ", ".join(unresolved)
            )
        inspection = StudyAssistant(
            theory_templates=self._workflow_registry.theory_templates()
        ).inspect_package(self._specification_dir(specification_id))
        if not inspection.valid:
            raise ValueError("SPECIFICATION_INVALID: resolve assistant validation issues first")
        metadata = {
            **metadata,
            "status": "approved",
            "approved_version": expected_version,
            "approved_by": approved_by,
        }
        directory = self._specification_dir(specification_id)
        metadata["snapshot_digest"] = self._snapshot_package(directory)
        self.persistence.record_package_version(
            specification_id,
            expected_version,
            self._package_content_hash(directory),
            None,
            "approved",
            metadata,
        )
        # Written only once the registry has accepted the content.
        (directory / "metadata.json").write_text(
            json.dumps(self._metadata_for_storage(metadata), indent=2, sort_keys=True)
        )
        return metadata

    def compile_study(
        self,
        source: str | Path | None,
        output: str | Path,
        *,
        specification_id: str | None = None,
    ) -> dict[str, Any]:
        package_provenance: dict[str, Any] | None = None
        if specification_id:
            specification = self.get_specification(specification_id)
            if specification["status"] != "approved":
                raise ValueError("SPECIFICATION_NOT_APPROVED: approve the draft before compilation")
            record = specification.get("provenance")
            if isinstance(record, Mapping):
                package_provenance = dict(record)
            source = Path(".genesis/specifications") / specification_id
        if source is None:
            raise ValueError("VALIDATION_ERROR: source or specification_id is required")
        source_path = self.resolve_path(source)
        output_path = self.resolve_path(output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_existed = output_path.exists()
        build = StudyCompiler(
            source_path,
            theory_templates=self._workflow_registry.theory_templates(),
            stored=bool(specification_id),
            package_provenance=package_provenance,
        ).compile(output_path)
        try:
            package_version = 0
            try:
                versions = self.persistence.list_package_versions(build.study_id)
                if versions:
                    package_version = int(versions[-1]["version"])
            except ValueError:
                package_version = 0
            package_content_hash = self._package_content_hash(source_path)
            build_manifest_path = build.path / "build_manifest.json"
            stamp_snapshot = False
            snapshot_digest = ""
            if package_version:
                for recorded in self.persistence.list_package_versions(str(build.study_id)):
                    if int(recorded["version"]) == int(package_version):
                        snapshot_digest = str(recorded.get("snapshot_digest", ""))
                        stamp_snapshot = bool(snapshot_digest)
                        break
            if (stamp_snapshot or package_provenance is not None) and build_manifest_path.is_file():
                import stat as _stat

                build_manifest_path.chmod(
                    _stat.S_IRUSR | _stat.S_IWUSR | _stat.S_IRGRP | _stat.S_IROTH
                )
                manifest_payload = json.loads(build_manifest_path.read_text())
                if stamp_snapshot:
                    manifest_payload["package_snapshot"] = snapshot_digest
                if package_provenance is not None:
                    manifest_payload["package_provenance"] = package_provenance
                build_manifest_path.write_text(
                    json.dumps(manifest_payload, indent=2, sort_keys=True)
                )
                # Recompute integrity for the touched manifest so verify_build
                # remains consistent.
                self._recompute_build_integrity(build.path)
            build_record = {
                "build_hash": build.build_hash,
                "study_id": build.study_id,
                "package_version": package_version,
                "package_content_hash": package_content_hash,
                "compiler_version": build.compiler_version
                if hasattr(build, "compiler_version")
                else "1.0",
                "created_at": datetime.now(UTC).isoformat(),
                "path": str(build.path),
            }
            if package_provenance is not None:
                build_record["package_provenance"] = package_provenance
            self.persistence.record_study_build(build_record)
        except BaseException:
            # A build nothing recorded would hold its path against a retry.
            if not output_existed:
                shutil.rmtree(build.path, ignore_errors=True)
            raise
        report = json.loads((build.path / "validation_report.json").read_text())
        warnings = list(report.get("warnings", []))
        # The profile store belongs to the workspace, not the package, so the
        # build stays byte-for-byte what the compiler wrote; the report is only
        # what this call returns.
        warnings.extend(
            self._model_profile_warnings(
                json.loads((build.path / "model_profiles.json").read_text()),
                json.loads((build.path / "processes.json").read_text()),
            )
        )
        return {
            "study_id": build.study_id,
            "build_hash": build.build_hash,
            "path": str(build.path),
            "manifest": build.manifest,
            "warnings": warnings,
        }

    def readback_build(self, build_ref: str | Path, *, model_profile_id: str) -> dict[str, Any]:
        """Read a compiled build back as prose, blind to the study's intent (gap D).

        Compilation says the package is well formed; the intent check says a
        declaration follows from what the researcher said. This says what the
        thing they are about to run actually does, to a reader who was never
        told what it was for -- which is the reading a reviewer will give it.

        Generated on request rather than at every compile: it costs a model call
        and is worth asking once a package is finished. Advisory always; it is
        recorded beside the build so an accepted reading is part of the evidence,
        never a gate the researcher has to argue with.
        """
        build_path = self.resolve_path(build_ref)
        manifest_path = build_path / "build_manifest.json"
        if not manifest_path.is_file():
            raise ValueError(f"BUILD_NOT_FOUND: no build manifest under {build_ref}")
        parts = {
            name: (build_path / name).read_text()
            for name in BUILD_PARTS
            if (build_path / name).is_file()
        }
        request = assemble_readback_request(parts)
        provider = self._elicitation_provider(model_profile_id)
        response = provider.generate(
            ProviderRequest(
                model=str(self.get_model_profile(model_profile_id)["model"]),
                system=READBACK_SYSTEM,
                prompt=request,
                parameters={"temperature": 0.1},
            )
        )
        record = readback_record(
            str(response.text),
            build_ref=str(build_ref),
            build_hash=str(json.loads(manifest_path.read_text()).get("build_hash", "")),
            model_profile=model_profile_id,
            request_digest=hashlib.sha256(request.encode()).hexdigest()[:16],
        )
        (build_path / "readback.json").write_text(json.dumps(record, indent=2))
        return record

    def create_run(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Create a run, accepting a build reference in the spelling one was asked for.

        ``/compile`` takes its output as a workspace-relative path
        ('builds/my-study') and records the build under the absolute one, so a
        researcher who names the build the same way they created it was told
        FK_VIOLATION: unknown build. Persistence has no workspace root and
        cannot resolve that; this layer does, so it normalises here.
        """
        build = payload.get("build")
        if isinstance(build, str) and build and not Path(build).is_absolute():
            # resolve_path refuses a relative path that climbs out of the
            # workspace, which is the right answer for a build reference too.
            payload = {**payload, "build": str(self.resolve_path(build))}
        if "max_events" in payload:
            # Every route into a run passes through here, so the cap is checked
            # once for all of them rather than only on the protocol route.
            payload = {
                **payload,
                "max_events": _validated_max_events(payload["max_events"], "RUN_CREATE"),
            }
        # Import and execution record these. A caller who supplied them was
        # trusted: imported_datasets became a path read, and imported_outcomes
        # (or outcomes) was served as the run's results.
        reserved = sorted(_RUN_CREATE_RESERVED.intersection(payload))
        if reserved:
            raise ValueError(
                "RUN_CREATE: "
                + ", ".join(reserved)
                + " are recorded by import and execution, not supplied when a run is created"
            )
        return self.persistence.create_run(payload)

    def get_run(self, run_id: str) -> dict[str, Any]:
        return self.persistence.get_run(run_id)

    def read_run(self, run_id: str) -> dict[str, Any]:
        """The stored run record with its estimated cost summary added.

        The summary is computed on each read from the committed events and then
        the run-level ones, so it cannot go stale in the record. ``get_run``
        stays the stored read callers that write the record back use, and does
        not carry the computed key.
        """
        run = self.get_run(run_id)
        summary = run_estimated_cost_summary(
            itertools.chain(self.persistence.iter_events(run_id), run.get("events") or []),
            run.get("executions") or [],
        )
        return {**run, "estimated_cost_summary": summary}

    def list_runs(self) -> list[dict[str, Any]]:
        return self.persistence.list_runs()

    def transition_run(self, run_id: str, target: str, expected_version: int) -> dict[str, Any]:
        current = self.get_run(run_id)
        if target == "paused" and current["status"] == "created":
            current = self.persistence.transition_run(run_id, "running", expected_version)
            return self.persistence.transition_run(run_id, "paused", current["version"])
        return self.persistence.transition_run(run_id, target, expected_version)

    @staticmethod
    def _run_package_provenance(build_manifest: Mapping[str, Any]) -> dict[str, Any]:
        """The package's provenance label, stated in every run manifest.

        The value is the build manifest's ``package_provenance`` mapping copied
        key for key, with ``imported_without_elicitation_record`` derived from
        its ``origin``: ``True`` for an imported package, ``False`` for one an
        elicitation session wrote, and ``"unknown"`` for any other origin. A
        derived value always replaces one the record carried, so the label can
        never be a claim the record made rather than one derived from it.

        The label is never guessed. A run with no build, or a build whose
        manifest holds no mapping record (a path build, one compiled before
        Issue #311, or a legacy unverified run), states exactly
        ``{"imported_without_elicitation_record": "unknown"}``.
        """
        record = build_manifest.get("package_provenance")
        if not isinstance(record, Mapping):
            return {"imported_without_elicitation_record": "unknown"}
        provenance = dict(record)
        origin = provenance.get("origin")
        provenance["imported_without_elicitation_record"] = (
            True if origin == "imported" else False if origin == "elicitation" else "unknown"
        )
        return provenance

    def _build_run_manifest(self, run: dict[str, Any]) -> dict[str, Any]:
        """Freeze the complete configuration governing this run (REP-001, 21.6).

        Covers package identity, build/protocol hashes, data provenance, named
        random streams, model/prompt versions, and the resolved runtime profile
        parameters. ``seed_scheme`` records which derivation
        the run's draws use: a new root starts on the current scheme, a new
        replay child records its lineage's scheme, and a manifest written
        without the key is read by its ``generated_at`` (see
        ``_resolve_seed_scheme``). ``package_provenance`` states whether the
        package was imported without an elicitation record, read only from the
        build's frozen manifest and never from the specification's live one.
        ``code_labels`` states, for each process with study code or a
        caller-supplied marker, whether that code is outside the package, is
        opaque, and is supplied by the caller, read only from the build's
        ``processes.json`` and, for package code, ``closure/code/declarations.yaml``,
        never from the specification or the editable package.
        """
        manifest: dict[str, Any] = {
            "run_id": run["id"],
            "condition_id": run.get("condition_id", "base"),
            "replication": int(run.get("replication", 1)),
            "generated_at": datetime.now(UTC).isoformat(),
            "genesis_version": __version__,
            "condition": dict(run.get("condition", {})),
        }
        # What this run chose about how much of the study to realise. These are
        # not part of the build -- two runs of one build may differ here -- but
        # a reader handed only the package cannot tell what was actually run
        # without them. Stated explicitly, including the nulls, so "no cap" is
        # something the record says rather than something absence implies.
        run_world = (
            run.get("initialization") if isinstance(run.get("initialization"), Mapping) else None
        )
        run_cap = int(run["max_events"]) if isinstance(run.get("max_events"), int) else None
        manifest["realisation"] = {
            "replication": int(run.get("replication", 1)),
            "max_events": run_cap,
            "initialization": dict(run_world) if run_world else None,
        }
        protocol: dict[str, Any] = {}
        build_manifest: dict[str, Any] = {}
        compiled_profiles: dict[str, dict[str, Any]] = {}
        code_identity: dict[str, dict[str, Any]] = {}
        build_ref = run.get("build") or run.get("build_path")
        if build_ref:
            build_path = self.resolve_path(build_ref)
            build_manifest = json.loads((build_path / "build_manifest.json").read_text())
            processes_path = build_path / "processes.json"
            if processes_path.is_file():
                processes = json.loads(processes_path.read_text())
                code_identity = _executor_code_identity(processes, build_path)
                code_labels = _process_code_labels(processes, build_path)
                if code_labels:
                    manifest["code_labels"] = code_labels
            if code_identity:
                manifest["executor_code"] = code_identity
            manifest["study_id"] = build_manifest.get("study_id")
            manifest["build_hash"] = build_manifest.get("build_hash")
            # Exact package identity: the compile-time StudyBuild record, never
            # the latest package version (an older build may be executed later).
            for record in self.persistence.list_study_builds():
                if str(record.get("path", "")) == str(build_path) or str(
                    record.get("build_hash", "")
                ) == str(build_manifest.get("build_hash", "")):
                    manifest["package_version"] = int(record.get("package_version", 0))
                    manifest["package_content_hash"] = str(record.get("package_content_hash", ""))
                    break
            manifest["compiler_version"] = build_manifest.get("compiler_version")
            protocol = json.loads((build_path / "protocol.json").read_text())
            manifest["protocol_hash"] = hashlib.sha256(
                json.dumps(protocol, sort_keys=True, separators=(",", ":")).encode()
            ).hexdigest()
            manifest["random_streams"] = [
                dict(stream) for stream in protocol.get("random_streams", [])
            ]
            data_provenance: dict[str, Any] = {}
            data_manifest_path = build_path / "data_manifest.json"
            if data_manifest_path.is_file():
                data_provenance["assets"] = dict(json.loads(data_manifest_path.read_text()))
            init_path = build_path / "initialization.json"
            if init_path.is_file():
                data_provenance["initialization"] = json.loads(init_path.read_text())
            # What the package declares is not what this run was seeded from: a
            # run may name its own world. Recording only the declaration left a
            # reader unable to tell which population produced these numbers.
            if isinstance(run.get("initialization"), Mapping):
                data_provenance["run_initialization"] = dict(run["initialization"])
            if data_provenance:
                manifest["data_provenance"] = data_provenance
            models_path = build_path / "model_profiles.json"
            if models_path.is_file():
                profiles = json.loads(models_path.read_text())
                compiled_profiles = {
                    str(p["id"]): p for p in profiles if isinstance(p, dict) and p.get("id")
                }
                manifest["model_versions"] = {
                    str(profile["id"]): str(profile.get("model", ""))
                    for profile in profiles
                    if isinstance(profile, dict) and profile.get("id")
                }
            prompts_path = build_path / "prompt_templates.json"
            if prompts_path.is_file():
                prompts = json.loads(prompts_path.read_text())
                manifest["prompt_versions"] = {
                    str(key): hashlib.sha256(str(value).encode()).hexdigest()[:16]
                    for key, value in prompts.items()
                }
            # Pin the predeclared observables alongside the rest of the
            # configuration, so a run records which measurement plan produced
            # its outcomes.
            if (build_path / "outcome_plan.json").is_file():
                manifest["outcome_plan_digest"] = outcome_plan_digest(
                    compile_outcome_plan(build_path)
                )
        # The package's provenance label travels with every run, read only from
        # the build's integrity-covered manifest and never from the
        # specification's live metadata. It is a top-level key and is never put
        # inside ``execution``, so no run's identity or digest moves.
        manifest["package_provenance"] = self._run_package_provenance(build_manifest)
        # Resolved runtime profile parameters plus the endpoint identity.
        resolved: dict[str, Any] = {}
        for profile_id in manifest.get("model_versions", {}):
            try:
                # The profile the executors call, honouring endpoint_ref.
                configured = self._public_model_profile(
                    self._runtime_profile(str(profile_id), compiled_profiles.get(profile_id, {}))
                )
            except (KeyError, ValueError):
                continue
            endpoint_identity = self._profile_identity(configured)
            resolved[str(profile_id)] = {
                "parameters": dict(configured.get("parameters", {})),
                "endpoint_hash": endpoint_identity,
            }
        if resolved:
            manifest["resolved_profiles"] = resolved
        if self._extensions is not None:
            # Record only the extensions this build's processes bind, not every
            # extension registered in the workspace, so a reader of the record
            # can tell which extension ran. The ids come from the build's
            # ``processes.json``, never from the specification or the editable
            # package. A build that binds none records no ``extensions`` key.
            used = _used_extension_ids(self.resolve_path(build_ref) if build_ref else None)
            manifests = [
                extension for extension in self._extensions.manifests() if extension.id in used
            ]
            if manifests:
                manifest["extensions"] = {
                    extension.id: {
                        "version": extension.version,
                        "integrity_hash": extension.integrity_hash,
                    }
                    for extension in manifests
                }
        matching = protocol.get("matching", {})
        matching = matching if isinstance(matching, dict) else {}
        # A replay child derives randomness from the ROOT source identity,
        # never from its own child run ID or from an intermediate replay in a
        # lineage, so recorded streams and runtime draws stay stable across
        # child IDs, replay-of-replay, imports and creation times.
        randomness = self._randomness_inputs(run)
        manifest["randomness_inputs"] = randomness
        # Record which derivation the run's draws use. Resolving first means a
        # replay child records its lineage's scheme explicitly, and a root
        # records the scheme it starts on; the record lives outside
        # ``execution`` so no digest built from it moves.
        manifest["seed_scheme"] = self._resolve_seed_scheme(run)
        # Retain the matching block so the seeds stay independently derivable
        # from the manifest alone (see verify_manifest_seeds).
        if matching:
            manifest["matching"] = dict(matching)
        streams = self.derive_manifest_seeds(randomness, manifest.get("random_streams"), matching)
        manifest["seeds"] = streams
        # Effective execution identity: one immutable manifest
        # resolved before execution, with the package closure digest pinned at
        # compile time and a scientific configuration digest independent of the
        # local run ID.
        package_closure_digest = str(build_manifest.get("package_closure_digest", ""))
        manifest["package_closure_digest"] = package_closure_digest
        if package_closure_digest:
            model_configuration_digest = hashlib.sha256(
                canonical_json(
                    {
                        "model_versions": manifest.get("model_versions", {}),
                        "resolved_profiles": manifest.get("resolved_profiles", {}),
                    }
                ).encode()
            ).hexdigest()
            execution = resolve_execution_manifest(
                condition_id=str(manifest["condition_id"]),
                factors=manifest.get("condition", {}).get("factors", {}),
                replication=int(manifest["replication"]),
                build_manifest=build_manifest,
                protocol=protocol,
                package_closure_digest=package_closure_digest,
                protocol_digest=str(manifest.get("protocol_hash", "")),
                model_configuration_digest=model_configuration_digest,
                outcome_plan_digest=str(manifest.get("outcome_plan_digest", "")),
                origin_experiment_id=run.get("experiment_id"),
                executor_code_digest=executor_code_digest(code_identity),
                # A capped run may stop before its declared termination, and a
                # run seeded from another world ran on other data. Neither is
                # the same effective configuration as a run without them, and
                # the experiment id that used to carry the world is dropped
                # from the scientific digest as lineage.
                max_events=run_cap,
                initialization_digest=(
                    hashlib.sha256(canonical_json(dict(run_world)).encode()).hexdigest()
                    if run_world
                    else ""
                ),
            )
            manifest["execution"] = execution
            manifest["scientific_config_digest"] = scientific_config_digest(execution)
        else:
            # Legacy/unverified build without a pinned closure.
            manifest["legacy_unverified"] = True
        return manifest

    @staticmethod
    def _recompute_build_integrity(build_path: Path) -> None:
        import stat as _stat

        integrity_path = build_path / "integrity_manifest.json"
        manifest_path = build_path / "build_manifest.json"
        integrity_path.chmod(_stat.S_IRUSR | _stat.S_IWUSR | _stat.S_IRGRP | _stat.S_IROTH)
        integrity = json.loads(integrity_path.read_text())
        integrity["build_manifest.json"] = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
        integrity["manifest_hash"] = integrity["build_manifest.json"]
        integrity_path.write_text(json.dumps(integrity, sort_keys=True, indent=2) + "\n")
        integrity_path.chmod(_stat.S_IRUSR | _stat.S_IRGRP | _stat.S_IROTH)

    @staticmethod
    def _package_content_hash(directory: Path) -> str:
        """Authoritative package digest (LIFE-002).

        Covers canonical YAML plus the execution-relevant assets that are not
        part of the top-level YAML: normalized prompts, schemas, and data
        digests. Extension namespaces live inside the canonical YAML files.
        """
        root = Path(directory)
        digest = hashlib.sha256()
        for name in sorted(root.glob("*.yaml")):
            digest.update(name.name.encode())
            digest.update(b"\0")
            digest.update(name.read_bytes())
        for relative in ("prompts", "schemas"):
            child = root / relative
            if not child.is_dir():
                continue
            for path in sorted(child.rglob("*")):
                if not path.is_file():
                    continue
                digest.update(relative.encode())
                digest.update(b"/")
                digest.update(path.relative_to(child).as_posix().encode())
                digest.update(b"\0")
                digest.update(path.read_bytes())
        data_dir = root / "data"
        if data_dir.is_dir():
            for path in sorted(data_dir.rglob("*")):
                if not path.is_file():
                    continue
                digest.update(b"data/")
                digest.update(path.relative_to(data_dir).as_posix().encode())
                digest.update(b"\0")
                digest.update(path.read_bytes())
        extensions_dir = root / "extensions"
        if extensions_dir.is_dir():
            for path in sorted(extensions_dir.rglob("*")):
                if not path.is_file():
                    continue
                digest.update(b"extensions/")
                digest.update(path.relative_to(extensions_dir).as_posix().encode())
                digest.update(b"\0")
                digest.update(path.read_bytes())
        return digest.hexdigest()

    def _record_package_version(
        self,
        specification_id: str,
        *,
        parent_version: int | None,
        status: str,
    ) -> dict[str, Any]:
        directory = self._specification_dir(specification_id)
        metadata = json.loads((directory / "metadata.json").read_text())
        content_hash = self._package_content_hash(directory)
        payload = {"title": metadata.get("title"), "content_hash": content_hash}
        return self.persistence.record_package_version(
            specification_id,
            int(metadata["version"]),
            content_hash,
            parent_version,
            status,
            payload,
        )

    def list_package_versions(self, specification_id: str) -> list[dict[str, Any]]:
        self.get_specification(specification_id)
        return self.persistence.list_package_versions(specification_id)

    def _attach_run_manifest(self, run: dict[str, Any]) -> dict[str, Any]:
        if run.get("manifest") is not None:
            return run
        return self.persistence.attach_run_manifest(run["id"], self._build_run_manifest(run))

    @staticmethod
    def _build_schema_catalog(build_path: Path) -> dict[str, Any]:
        schemas_path = build_path / "schemas.json"
        return json.loads(schemas_path.read_text()) if schemas_path.is_file() else {}

    @staticmethod
    def _build_model_profiles(build_path: Path) -> dict[str, Any]:
        models_path = build_path / "model_profiles.json"
        return {
            profile["id"]: profile
            for profile in (json.loads(models_path.read_text()) if models_path.is_file() else [])
        }

    @staticmethod
    def _build_prompt_templates(build_path: Path) -> dict[str, Any]:
        prompts_path = build_path / "prompt_templates.json"
        return json.loads(prompts_path.read_text()) if prompts_path.is_file() else {}

    def _frozen_invocation_keys(
        self,
        run_id: str,
        recorded: dict[str, Any],
        *,
        phase_boundary: int | None,
        event_boundary: str | None,
    ) -> set[tuple[Any, ...]]:
        """Invocation keys (phase, attempt, actors) frozen by a phase/event boundary.

        A phase boundary freezes every invocation at phase < N. An event
        boundary freezes every invocation whose committed event precedes or is
        the given source event.
        """
        if phase_boundary is None and event_boundary is None:
            return set()
        target_order: int | None = None
        if event_boundary is not None:
            for order, event in enumerate(self.trace_run(run_id)):
                if str(event.get("event_id", "")) == event_boundary:
                    target_order = order
                    break
            if target_order is None:
                raise ValueError(f"REPLAY_BOUNDARY: unknown source event '{event_boundary}'")
        # Earliest committed order of each invocation in the source trace.
        # Only an event boundary needs it, so a phase boundary does not read
        # the trace at all.
        invocation_order: dict[str, int] = {}
        if event_boundary is not None:
            for order, event in enumerate(self.trace_run(run_id)):
                invocation = str(event.get("invocation_id", ""))
                if invocation and invocation not in invocation_order:
                    invocation_order[invocation] = order
        # Keys carry the process id: invocation coordinates alone are shared
        # across processes that run in the same phase for the same actors, so a
        # pooled key set froze recordings belonging to processes that were
        # never inside the prefix.
        frozen: set[tuple[Any, ...]] = set()
        for process_id, records in recorded.items():
            for record in records:
                if phase_boundary is not None and record["phase"] < phase_boundary:
                    frozen.add(
                        (str(process_id), record["phase"], record["attempt"], record["actors"])
                    )
        if event_boundary is not None:
            artifacts = self.artifacts_for_run(run_id)
            for artifact in artifacts:
                payload = artifact["payload"]
                if not isinstance(payload, dict):
                    continue
                invocation = str(payload.get("invocation_id", ""))
                claim_order = invocation_order.get(invocation)
                if (
                    invocation
                    and claim_order is not None
                    and target_order is not None
                    and claim_order <= target_order
                ):
                    frozen.add(
                        (
                            str(payload.get("process_id", "")),
                            int(payload.get("phase", 0)),
                            int(payload.get("attempt", 1)),
                            tuple(str(item) for item in payload.get("actors", [])),
                        )
                    )
        return frozen

    def _prefix_invocation_coordinates(
        self,
        run_id: str,
        *,
        phase_boundary: int | None,
        event_boundary: str | None,
        frozen_processes: set[str],
    ) -> set[tuple[str, tuple[str, ...], int | float]]:
        """The invocation coordinates ``(process, actors, phase)`` inside a prefix.

        The rule is the one ``_frozen_invocation_keys`` applies to recorded
        attempts, but read from every committed row: an invocation that paused
        after its last attempt has no committed artifact, and its marker must
        still be found. An event boundary orders an invocation by its first
        committed row, so all attempts of one invocation stay inside or outside
        the prefix together.
        """
        if phase_boundary is None and event_boundary is None and not frozen_processes:
            return set()
        events = self.trace_run(run_id, evidence=False)
        target_order: int | None = None
        invocation_order: dict[str, int] = {}
        if event_boundary is not None:
            for order, event in enumerate(events):
                if str(event.get("event_id", "")) == event_boundary:
                    target_order = order
                    break
            if target_order is None:
                raise ValueError(f"REPLAY_BOUNDARY: unknown source event '{event_boundary}'")
            for order, event in enumerate(events):
                invocation = str(event.get("invocation_id", ""))
                if invocation and invocation not in invocation_order:
                    invocation_order[invocation] = order
        inside: set[tuple[str, tuple[str, ...], int | float]] = set()
        for event in events:
            process_id = str(event.get("process_id") or "")
            if not process_id:
                continue
            if phase_boundary is not None:
                if not int(event.get("phase", 0)) < phase_boundary:
                    continue
            elif frozen_processes and process_id not in frozen_processes:
                continue
            if event_boundary is not None:
                invocation = str(event.get("invocation_id", ""))
                first_order = invocation_order.get(invocation)
                if first_order is None or target_order is None or first_order > target_order:
                    continue
            inside.add(
                (
                    process_id,
                    tuple(str(actor) for actor in event.get("actors") or ()),
                    event.get("phase", 0),
                )
            )
        return inside

    def _recorded_attempt_coordinates(
        self, run_id: str
    ) -> set[tuple[str, tuple[str, ...], int | float]]:
        """Every invocation the source's trace records, whatever its outcome."""
        coordinates: set[tuple[str, tuple[str, ...], int | float]] = set()
        for event in self.trace_run(run_id, evidence=False):
            process_id = str(event.get("process_id") or "")
            if not process_id:
                continue
            coordinates.add(
                (
                    process_id,
                    tuple(str(actor) for actor in event.get("actors") or ()),
                    event.get("phase", 0),
                )
            )
        return coordinates

    def _stored_replay_lineage(self, run_id: str) -> dict[str, Any] | None:
        """The non-empty replay lineage an import stored under the run's origin.

        A local replay child keeps ``replay_of`` and no origin lineage; only an
        imported run has this, so the ancestor refusal it enables stays off
        every local replay.
        """
        origin = (self.get_run(run_id).get("manifest") or {}).get("origin")
        if not isinstance(origin, Mapping):
            return None
        lineage = origin.get("replay_lineage")
        if not isinstance(lineage, Mapping) or not lineage:
            return None
        return dict(lineage)

    def _refuse_unreachable_prefix_attempts(
        self,
        run_id: str,
        processes: list[Mapping[str, Any]],
        *,
        prefix: set[tuple[str, tuple[str, ...], int | float]],
    ) -> None:
        """Refuse a partial/branch replay whose records cannot reach a prefix success.

        The frozen prefix re-executes failed attempts with no recording and no
        provider, so it must be allowed the attempts the source earned by
        pausing on invalid output. When the readable lineage grants fewer than
        the attempt the source recorded as successful -- or carries a marker
        with no recorded success at all -- the child would be created and fail
        attempt after attempt with a divergence message. Refuse by name, before
        the child exists, through the same limit rule the controller enforces.

        An imported source has no ``replay_of`` to follow, so the grant its
        ancestor earned is not in the workspace; the same shortfall names that
        ancestor with ``REPLAY_ANCESTOR_MISSING`` instead.
        """
        if not prefix:
            return
        self._refuse_unreachable_attempts(run_id, processes, prefix)

    def _refuse_unreachable_full_attempts(
        self,
        run_id: str,
        processes: list[Mapping[str, Any]],
    ) -> None:
        """Refuse a FULL replay of an imported run its own records cannot carry.

        Only a source with a stored lineage reaches this: a local full replay
        has always replayed the whole trajectory from recordings and this rule
        is not applied to it.
        """
        self._refuse_unreachable_attempts(
            run_id, processes, self._recorded_attempt_coordinates(run_id)
        )

    def _refuse_unreachable_attempts(
        self,
        run_id: str,
        processes: list[Mapping[str, Any]],
        coordinates: set[tuple[str, tuple[str, ...], int | float]],
    ) -> None:
        """Apply the one reachability rule to the invocations served from records."""
        if not coordinates:
            return
        lineage = self._stored_replay_lineage(run_id)
        counts = self._replay_attempt_grant_counts(run_id)
        max_attempts: dict[str, int] = {}
        for process in processes:
            retry_policy = process.get("retry_policy")
            declared = (
                retry_policy.get("max_attempts", 1) if isinstance(retry_policy, Mapping) else 1
            )
            max_attempts[str(process["id"])] = int(declared)
        successes: dict[tuple[str, tuple[str, ...], int | float], int] = {}
        for event in self.trace_run(run_id, evidence=False):
            if event.get("kind") != "process_completed":
                continue
            process_id = str(event.get("process_id") or "")
            if not process_id:
                continue
            key = (
                process_id,
                tuple(str(actor) for actor in event.get("actors") or ()),
                event.get("phase", 0),
            )
            attempt = int(event.get("attempt", 1))
            successes[key] = max(successes.get(key, 0), attempt)
        for process_id, actors, phase in sorted(coordinates, key=str):
            granted = counts.get((process_id, actors, phase), 0)
            limit = _attempt_limit_for(max_attempts.get(process_id, 1), granted)
            success = successes.get((process_id, actors, phase))
            if success is None and not granted:
                continue
            if success is not None and success <= limit:
                continue
            if lineage is not None:
                raise ValueError(
                    self._ancestor_missing_message(
                        run_id,
                        lineage,
                        process_id=process_id,
                        actors=actors,
                        phase=phase,
                        success=success,
                        granted=granted,
                        limit=limit,
                    )
                )
            if success is None:
                raise ValueError(
                    "REPLAY_ATTEMPTS_UNREACHABLE: the frozen prefix's invocation of "
                    f"'{process_id}' at phase={phase} actors={list(actors)} has no "
                    "recorded success, but its lineage carries an output_invalid "
                    f"marker; the records give it {granted} grant(s) and a limit of "
                    f"{limit}, which reaches no recorded success"
                )
            raise ValueError(
                "REPLAY_ATTEMPTS_UNREACHABLE: the frozen prefix's invocation of "
                f"'{process_id}' at phase={phase} actors={list(actors)} recorded "
                f"success at attempt {success}, but the records give it {granted} "
                f"grant(s) and a limit of {limit}; the replay would fail before "
                "the attempt the source recorded"
            )

    @staticmethod
    def _ancestor_missing_message(
        run_id: str,
        lineage: Mapping[str, Any],
        *,
        process_id: str,
        actors: tuple[str, ...],
        phase: int | float,
        success: int | None,
        granted: int,
        limit: int,
    ) -> str:
        """Name the imported run, its missing ancestor and how to recover."""
        source = str(lineage.get("source_run_id") or lineage.get("root_source_run_id") or "")
        root = str(lineage.get("root_source_run_id") or "")
        ancestor = f"replay source '{source}'" if source else "its replay source"
        if root and root != source:
            ancestor += f" (root source '{root}')"
        if success is None:
            facts = (
                f"the invocation of '{process_id}' at phase={phase} "
                f"actors={list(actors)} has no recorded success, but its records "
                "carry an output_invalid marker; the records give it "
                f"{granted} grant(s) and a limit of {limit}, which reaches no "
                "recorded success"
            )
        else:
            facts = (
                f"the invocation of '{process_id}' at phase={phase} "
                f"actors={list(actors)} recorded success at attempt {success}, "
                f"but the records give it {granted} grant(s) and a limit of "
                f"{limit}; the replay would fail before the attempt the source "
                "recorded"
            )
        return (
            f"REPLAY_ANCESTOR_MISSING: the imported run '{run_id}' cannot replay "
            f"from its own records: {facts}. The attempt allowance this replay "
            f"needs belongs to {ancestor}. Replay the source run in the workspace "
            "that holds it, or import that run's reproducibility bundle and "
            "replay it."
        )

    def _build_executors(
        self,
        build_path: Path | None,
        processes: list[Mapping[str, Any]],
        schema_catalog: dict[str, Any],
        model_profiles: dict[str, Any],
        prompt_templates: dict[str, Any],
        *,
        overrides: Mapping[str, Any] | None = None,
        cancel_event: threading.Event | None = None,
    ) -> dict[str, Any]:
        """Construct the executor registry for one run (shared by run and replay)."""
        executors: dict[str, Any] = {}
        override_map = dict(overrides or {})
        try:
            schema_catalog_validator = PackageSchemaCatalog(schema_catalog)
        except SchemaValidationError:
            # Fall back to no per-process catalog binding; validate_schema still
            # enforces the declared dialect for a standalone schema.
            schema_catalog_validator = None
        for process in processes:
            binding = process.get("executor", {})
            if process["id"] in override_map:
                injected = override_map[process["id"]]
                executors[process["id"]] = (
                    injected
                    if hasattr(injected, "execute")
                    else CallableExecutor(injected, str(binding.get("mode", "deterministic")))
                )
                continue
            mode = str(binding.get("mode", "deterministic"))
            if mode == "stochastic":
                function = _resolve_executor_callable(
                    binding.get("parameters", {}).get("function"),
                    build_path,
                    process_id=str(process["id"]),
                )
                executors[process["id"]] = StochasticExecutor(function)
                continue
            if mode == "computational":
                entry = _resolve_executor_callable(
                    binding.get("parameters", {}).get("entry_point"),
                    build_path,
                    process_id=str(process["id"]),
                )
                executors[process["id"]] = CallableExecutor(entry, "computational")
                continue
            if mode == "rule":
                executors[process["id"]] = RuleExecutor(binding.get("parameters", {}))
                continue
            if mode == "state-transition":
                executors[process["id"]] = StateTransitionExecutor(binding.get("parameters", {}))
                continue
            if mode == "operations":
                executors[process["id"]] = OperationsExecutor(
                    binding.get("parameters", {}), process
                )
                continue
            if mode == "recorded_artifact":
                declared = binding.get("parameters", {}).get("outputs")
                executors[process["id"]] = (
                    RecordedArtifactExecutor(dict(declared))
                    if isinstance(declared, Mapping)
                    else DeterministicExecutor(
                        lambda _invocation: {"recorded": False, "code": "EXECUTOR_NO_RECORDING"}
                    )
                )
                continue
            if mode == "extension":
                extension_ref = str(binding.get("extension_ref", ""))
                if self._extensions is None:
                    raise ValueError(
                        f"EXECUTOR_UNREGISTERED: no extensions registered for '{extension_ref}'"
                    )
                try:
                    factory = self._extensions.get(extension_ref)
                except KeyError as exc:
                    raise ValueError(
                        f"EXECUTOR_UNREGISTERED: extension '{extension_ref}' is not registered"
                    ) from exc
                executors[process["id"]] = CallableExecutor(factory, "extension")
                continue
            if mode == "deterministic":
                executors[process["id"]] = DeterministicExecutor(lambda _invocation: {})
                continue
            if mode not in {"generative", "semantic-evaluator"}:
                raise ValueError(f"EXECUTOR_UNAVAILABLE: unknown executor mode '{mode}'")
            if build_path is None:
                raise ValueError(f"MODEL_PROFILE: {mode} processes require a compiled build")
            profile_id = binding.get("model_profile")
            if not isinstance(profile_id, str) or profile_id not in model_profiles:
                raise ValueError(
                    f"MODEL_PROFILE: compiled process references unknown profile {profile_id}"
                )
            profile = model_profiles[profile_id]
            configured = self._runtime_profile(profile_id, profile)
            provider_kind = str(profile.get("provider") or "")
            if provider_kind not in SUPPORTED_MODEL_PROVIDERS:
                raise ValueError(f"MODEL_PROVIDER: unsupported provider {profile.get('provider')}")
            resolved_build = json.loads((build_path / "build_manifest.json").read_text())
            _check_profile_drift(
                profile_id, configured, profile, str(resolved_build.get("build_hash", ""))
            )
            prompt_ref = process.get("prompt_ref")
            prompt_template = (
                prompt_templates.get(prompt_ref, "{context}")
                if isinstance(prompt_ref, str)
                else "{context}"
            )
            parameters = {
                **dict(configured.get("parameters", {})),
                **dict(profile.get("parameters", {})),
            }
            misplaced = sorted(set(parameters) & set(OPERATIONAL_PROFILE_FIELDS))
            if misplaced:
                # These would be sent to the provider as request fields (CON-002).
                raise ValueError(
                    f"MODEL_PARAMETERS: profile '{profile_id}' declares operational settings "
                    f"in parameters: {', '.join(misplaced)}"
                )
            output_schema = None
            output_schema_validator = None
            output_schema_ref: str | None = None
            output_key = "response"
            # Outputs are properties of the compiled process, not the executor binding.
            compiled_outputs = process.get("outputs")
            if isinstance(compiled_outputs, list) and compiled_outputs:
                schema_ref = compiled_outputs[0].get("schema_ref")
                artifact_type = compiled_outputs[0].get("artifact_type")
                if isinstance(artifact_type, str):
                    output_key = artifact_type
                if (
                    isinstance(schema_ref, str)
                    and schema_catalog
                    and schema_ref not in schema_catalog
                ):
                    # A model's output declares a schema the build does not carry.
                    # Binding it only when present let the process run with no
                    # schema at all, so its output was committed unvalidated. A
                    # build compiled before the compiler refused this can still
                    # carry it, so it is refused here too, by name.
                    raise ValueError(
                        f"OUTPUT_SCHEMA_MISSING: process '{process.get('id')}' declares output "
                        f"schema '{schema_ref}', which this build does not carry; recompile "
                        "the package"
                    )
                if isinstance(schema_ref, str) and schema_ref in schema_catalog:
                    output_schema = schema_catalog[schema_ref]
                    output_schema_ref = schema_ref
                    if schema_catalog_validator is not None:
                        bound_schema_id = schema_ref
                        catalog_validator = schema_catalog_validator

                        def output_schema_validator(
                            value: Any,
                            _validator: PackageSchemaCatalog = catalog_validator,
                            _schema_id: str = bound_schema_id,
                        ) -> list[SchemaDiagnostic]:
                            return _validator.validate(_schema_id, value)

            if mode == "semantic-evaluator" and output_schema is None:
                raise ValueError(
                    "SEMANTIC_EVALUATOR_SCHEMA: semantic-evaluator requires "
                    "a declared output schema"
                )
            # Ask for the output schema only when the package model declares the
            # capability and nothing in the merged parameters already says how to
            # format the reply. An explicit response_format wins, and a profile
            # that cannot take the format must not be sent it.
            added_parameters: frozenset[str] = frozenset()
            capabilities = profile.get("capabilities")
            if (
                mode in {"generative", "semantic-evaluator"}
                and provider_kind == "openai-compatible"
                and isinstance(capabilities, (list, tuple))
                and "structured-output" in capabilities
                and output_schema is not None
                and output_schema_ref is not None
                and "response_format" not in parameters
            ):
                parameters = {
                    **parameters,
                    "response_format": {
                        "type": "json_schema",
                        "json_schema": {
                            "name": output_schema_ref[:64],
                            "schema": output_schema,
                        },
                    },
                }
                added_parameters = frozenset({"response_format"})
            provider: Any
            if provider_kind == "answer-pool":
                provider = self._answer_pool_provider(configured)
            else:
                provider = OpenAICompatibleProvider(
                    base_url=str(configured["base_url"]),
                    model=str(configured["model"]),
                    api_key_env=str(configured["api_key_env"]),
                    api_key=configured.get("api_key"),
                    timeout=float(configured.get("timeout", 60)),
                    cancel_event=cancel_event,
                    max_retries=int(configured.get("max_retries", DEFAULT_MAX_RETRIES)),
                    added_parameters=added_parameters,
                )
            executors[process["id"]] = ProviderExecutor(
                provider,
                model=str(profile["model"]),
                prompt_template=str(prompt_template),
                parameters=parameters,
                output_schema=output_schema,
                output_schema_validator=output_schema_validator,
                output_key=output_key,
                mode=mode,
                max_repairs=int(profile.get("max_repairs", 1)),
                cancel_event=cancel_event,
            )
        return executors

    def execute_run(
        self,
        run_id: str,
        *,
        executor_overrides: Mapping[str, Any] | None = None,
        max_concurrency: int | Mapping[str, int] | None = None,
        _attempt_grants: Mapping[str, int] | None = None,
        _protocol_cell: bool = False,
    ) -> dict[str, Any]:
        """Execute a run; ``_attempt_grants`` is full replay's internal limit grant.

        A run with ``replay_of`` executed again without caller-supplied executor
        overrides is first given the replay executors and attempt allowance its
        stored lineage and its source's committed rows build, so a resumed replay
        child continues as a replay instead of calling a provider for a recorded
        invocation. A record that cannot be rebuilt is refused with
        ``REPLAY_RESUME_REFUSED`` before the run changes.

        ``_attempt_grants`` is keyword-only and private: it maps an invocation id
        of THIS run to the extra attempt sets its source recorded, and only
        ``replay_run`` and the resume rebuild in ``_rebuild_replay_plan`` build
        it. No route, CLI flag or run-record field reads it.

        ``_protocol_cell`` is keyword-only and private: only ``execute_protocol``'s
        two dispatch paths pass it, so a refusal there marks the cell failed with
        the reason. No route, CLI flag or run-record field reads it, which keeps a
        single ``execute_run`` refusal leaving the run as it was.
        """
        run = self.get_run(run_id)
        # A malformed override is refused before the run changes state -- even for
        # a completed run, which would otherwise ignore it -- so a typo never leaves
        # a run marked failed or passes unnoticed (CON-003).
        override = self.validate_execution_options(run, max_concurrency=max_concurrency)
        if run["status"] == "completed":
            return run
        with self._executing_lock:
            if run_id in self._executing_runs:
                raise ValueError(
                    f"RUN_ALREADY_EXECUTING: run '{run_id}' is already executing in this process"
                )
            self._executing_runs.add(run_id)
        lease: _RunLease | None = None
        try:
            # A replay child executed again without caller-supplied overrides
            # (resume_run, the resume/execute routes, the CLI) is continued as
            # the replay it started as. The rebuild runs before the claim and
            # before any transition, so a refusal leaves the child as it was.
            if executor_overrides is None and run.get("replay_of"):
                executor_overrides, _attempt_grants = self._rebuild_replay_plan(run)
            # The in-process set cannot see another process. The lease can: a
            # script resuming a run that a server is still executing is refused
            # instead of writing a second execution into the same record.
            lease = _RunLease(self.persistence, run_id, self._lease_owner, self.LEASE_TTL_SECONDS)
            lease.start()
            self._leases[run_id] = lease
            return self._execute_claimed_run(
                run_id,
                executor_overrides=executor_overrides,
                max_concurrency=override,
                _attempt_grants=_attempt_grants,
                _protocol_cell=_protocol_cell,
            )
        finally:
            if lease is not None:
                lease.stop()
                self._leases.pop(run_id, None)
            with self._executing_lock:
                self._executing_runs.discard(run_id)

    def resume_run(
        self, run_id: str, *, max_concurrency: int | Mapping[str, int] | None = None
    ) -> dict[str, Any]:
        """Continue a run that paused, or whose executing process stopped.

        Resuming used to be a status change only: 'resume' set the run running and
        nothing executed it. It now executes the run from its last committed event.
        """
        run = self.get_run(run_id)
        if run["status"] not in {"paused", "running"}:
            raise ValueError(
                f"RUN_TRANSITION: only a paused or interrupted run can be resumed; "
                f"run '{run_id}' is {run['status']}"
            )
        return self.execute_run(run_id, max_concurrency=max_concurrency)

    def _rebuild_replay_plan(self, run: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, int]]:
        """Rebuild a replay child's executors and grant, or refuse it by name.

        A run with ``replay_of`` that is executed again without caller-supplied
        overrides continues as the replay it started as: its stored mode and
        boundary are resolved by the one builder against the source's committed
        rows as they are at the resume. When the child's own record or its
        source no longer resolves, the resume is refused with
        ``REPLAY_RESUME_REFUSED`` before the run transitions, so the child keeps
        its status, version, executions and ledger and stays resumable once the
        source is back. The other replay refusals are raised unchanged.
        """
        child_id = str(run.get("id", ""))
        source_id = str(run.get("replay_of") or "")
        stored_mode = run.get("replay_mode")
        try:
            mode = ReplayMode(str(stored_mode))
        except ValueError:
            mode = None
        if mode is None or mode not in {
            ReplayMode.FULL,
            ReplayMode.PARTIAL,
            ReplayMode.BRANCH,
        }:
            raise ValueError(
                _replay_resume_refusal(
                    child_id,
                    source_id,
                    f"its stored replay mode {stored_mode!r} is not full, partial or branch",
                )
            )
        try:
            self.get_run(source_id)
        except NotFoundError:
            raise ValueError(
                _replay_resume_refusal(
                    child_id,
                    source_id,
                    f"run '{source_id}' is not in this workspace",
                )
            ) from None
        try:
            return self._replay_executor_plan(source_id, mode, run.get("replay_boundary"), child_id)
        except ValueError as exc:
            # A stored boundary that no longer resolves against the source is
            # the child's own record failing, so it is reported as this refusal
            # with the boundary error as its cause.
            if not str(exc).startswith("REPLAY_BOUNDARY"):
                raise
            raise ValueError(_replay_resume_refusal(child_id, source_id, str(exc))) from exc

    def _execute_claimed_run(
        self,
        run_id: str,
        *,
        executor_overrides: Mapping[str, Any] | None,
        max_concurrency: int | dict[str, int] | None,
        _attempt_grants: Mapping[str, int] | None = None,
        _protocol_cell: bool = False,
    ) -> dict[str, Any]:
        """Execute a run this process has claimed, logging how it ended."""
        started = [False]
        failure: dict[str, Any] = {}
        # A protocol cell is marked failed by a refusal only when it was
        # ``created`` when dispatched: a paused cell refused in preflight keeps
        # its status and record. Read before the body, which never moves a
        # run out of ``created`` before its preflight passes.
        dispatched_status = self.get_run(run_id)["status"] if _protocol_cell else None
        try:
            result = self._execute_claimed_run_body(
                run_id,
                executor_overrides=executor_overrides,
                max_concurrency=max_concurrency,
                started=started,
                failure=failure,
                _attempt_grants=_attempt_grants,
            )
        except Exception as exc:
            # A lost lease leaves the run to the process that took it over.
            if str(exc).startswith("RUN_LEASE_LOST"):
                event = "run_stopped"
            else:
                event = "run_failed" if started[0] else "run_refused"
            if event == "run_failed" and failure.get("kind"):
                # A failed run says why: the record's kind, process, phase and
                # error, and whether the reason reached the run record. Its
                # error is GENESIS's own text, never the executor's exception.
                self._log_event(
                    event,
                    run_id=run_id,
                    **{key: failure.get(key) for key in ("kind", "process_id", "phase", "error")},
                    failed_by_recorded=failure.get("failed_by_recorded", False),
                )
            elif event == "run_refused" and _protocol_cell:
                # A refused protocol cell records why, so GET /runs/{id} no
                # longer shows a run that looks as if it never ran. The write
                # is the only one made here: a rejected or failed write leaves
                # the cell exactly as it was.
                cell_failed = self._mark_refused_cell(run_id, dispatched_status, exc)
                self._log_event(event, run_id=run_id, error=exc, cell_failed=cell_failed)
            else:
                self._log_event(event, run_id=run_id, error=exc)
            raise
        if result["status"] == "paused":
            paused = ((self.get_run(run_id).get("executions") or [{}])[-1]).get("paused_by") or {}
            self._log_event(
                "run_paused",
                run_id=run_id,
                **{k: paused.get(k) for k in ("kind", "status", "process_id", "phase", "error")},
            )
        else:
            self._log_event("run_ended", run_id=run_id, status=result["status"])
        return result

    def _execute_claimed_run_body(
        self,
        run_id: str,
        *,
        executor_overrides: Mapping[str, Any] | None,
        max_concurrency: int | dict[str, int] | None,
        started: list[bool],
        failure: dict[str, Any] | None = None,
        _attempt_grants: Mapping[str, int] | None = None,
    ) -> dict[str, Any]:
        """Execute a run this process has claimed (see ``execute_run``).

        A run still marked ``running`` here is not executing in this process --
        the claim would have refused it -- so its last execution either was
        resumed through a status change or ended without recording an outcome
        (a crashed or killed process). It is resumed, and the execution record
        says which status it was resumed from.
        """
        run = self.get_run(run_id)
        if run["status"] == "completed":
            return run
        if run["status"] not in {"created", "paused", "running"}:
            raise ValueError(f"RUN_TRANSITION: cannot execute run in {run['status']} status")
        # Operational preflight happens before the state transition so a denied
        # dispatch never leaves the run persisted as "running".
        try:
            usage = shutil.disk_usage(self.workspace)
        except OSError:
            usage = None
        if usage is not None and usage.free < 100 * 1024 * 1024:
            raise ValueError(
                f"OPERATIONS_BLOCKED: disk space below dispatch threshold ({usage.free} free)"
            )
        resumed_from = str(run["status"])
        # Everything that can fail before execution -- the frozen build no longer
        # matching, a missing or unreadable build -- is checked before the run
        # becomes "running", so such a failure leaves the run as it was.
        self._check_build_unchanged(run)
        self._check_executor_code_unchanged(run)
        self._check_used_extensions_unchanged(run)
        # Unpinned study code refuses the dispatch, so it belongs with the other
        # preflight checks. Raised from inside _dispatch_run it fired after the
        # transition, leaving the run persisted as failed and un-runnable --
        # the opposite of what the comment two lines above promises.
        self._check_run_code_pinned(run, executor_overrides)
        # A build may mark a deterministic executor as supplied at run time.
        # The marker is the author's statement that the caller supplies the
        # callable, so a run that does not would execute the mode's inert
        # executor and silently produce nothing. Checked before the transition,
        # like the other preflight refusals, and exempted exactly for runs under
        # a replay plan, which re-execute from recorded invocations.
        self._check_marked_executors_supplied(run, executor_overrides)
        self._check_build_settings_current(run)
        # Profile drift refuses the dispatch; checked here it leaves the run as it
        # was, where raised inside the dispatch it left the run failed.
        self._check_model_profiles_current(run, executor_overrides)
        # The run's stored seed scheme decides every seed it draws, so an
        # unknown value or an unreadable record is refused before the
        # transition too: the run keeps the status and record it had (d8).
        self._resolve_seed_scheme(run)
        manifest = None
        if run.get("manifest") is None and resumed_from != "running":
            manifest = self._build_run_manifest(run)
        if resumed_from in {"created", "paused"}:
            run = self.persistence.transition_run(run_id, "running", run["version"])
        started[0] = True
        self._log_event("run_started", run_id=run_id, resumed_from=resumed_from)
        failure = failure if failure is not None else {}
        try:
            if run.get("manifest") is None:
                run = self.persistence.attach_run_manifest(
                    run_id, manifest if manifest is not None else self._build_run_manifest(run)
                )
            return self._dispatch_run(
                run_id,
                run,
                executor_overrides=executor_overrides,
                max_concurrency=max_concurrency,
                resumed_from=resumed_from if resumed_from != "created" else None,
                failure=failure,
                _attempt_grants=_attempt_grants,
            )
        except Exception as exc:
            latest = self.get_run(run_id)
            # A lost lease means another process holds the run: its status is that
            # process's to set, and marking it failed would end a run still going.
            # A failure the dispatch already recorded is not recorded twice, and a
            # rejected transition is never retried with a re-read version.
            if (
                latest["status"] == "running"
                and not str(exc).startswith("RUN_LEASE_LOST")
                and not failure.get("_handled")
            ):
                failure["_handled"] = True
                self._record_started_run_failure(
                    run_id,
                    latest,
                    exc,
                    controller=None,
                    failure=failure,
                    append_segment=not failure.get("_execution_recorded", False),
                )
            raise

    def _check_build_unchanged(self, run: Mapping[str, Any]) -> None:
        """Refuse to continue a run whose build no longer matches its frozen manifest.

        The manifest pins the build a run started with; replacing the build at
        the same path would otherwise resume the run under a different protocol
        while its record still names the original build.
        """
        manifest = run.get("manifest")
        build_ref = run.get("build") or run.get("build_path")
        if not isinstance(manifest, Mapping) or not build_ref or not manifest.get("build_hash"):
            return
        build_manifest = self.resolve_path(build_ref) / "build_manifest.json"
        current = json.loads(build_manifest.read_text()).get("build_hash")
        if current != manifest["build_hash"]:
            raise ValueError(
                f"RUN_BUILD_CHANGED: run '{run['id']}' was frozen against build "
                f"{str(manifest['build_hash'])[:12]}, but {build_ref} now holds build "
                f"{str(current)[:12]}; restore that build or start a new run"
            )

    def _check_build_settings_current(self, run: Mapping[str, Any]) -> None:
        """Refuse a build carrying retired execution settings, on any run path."""
        build_ref = run.get("build") or run.get("build_path")
        if not build_ref:
            return
        protocol_path = self.resolve_path(build_ref) / "protocol.json"
        if not protocol_path.is_file():
            return
        try:
            protocol = json.loads(protocol_path.read_text())
        except (OSError, ValueError):
            return
        if isinstance(protocol, Mapping):
            _refuse_retired_protocol_settings(protocol)

    def _check_run_code_pinned(
        self, run: Mapping[str, Any], executor_overrides: Mapping[str, Any] | None
    ) -> None:
        """Preflight form of the pinned-code check, reading the run's own build."""
        build_ref = run.get("build") or run.get("build_path")
        if not build_ref:
            return
        build_path = self.resolve_path(build_ref)
        processes_path = build_path / "processes.json"
        if not processes_path.is_file():
            return
        self._check_executor_code_pinned(
            run, json.loads(processes_path.read_text()), executor_overrides, build_path
        )

    @staticmethod
    def _check_executor_code_pinned(
        run: Mapping[str, Any],
        processes: Iterable[Any],
        executor_overrides: Mapping[str, Any] | None,
        build_path: Path | None = None,
    ) -> None:
        """Refuse to run study code that nothing pins, and validate package code.

        A reference whose source could not be located is recorded without a
        digest, and a record without one is skipped by the change check for
        ever. The code still ran: a module that becomes importable later -- one
        a path change brings into view -- executed with nothing to compare it
        against, and no RUN_CODE_CHANGED could ever fire for it.

        A reserved ``package:<module>:<function>`` reference is instead resolved
        from the build's closure; a malformed, absent or non-callable one is
        refused with ``EXECUTOR_UNAVAILABLE`` here, before the run changes
        status, exactly as the dispatch would refuse it later. The load is the
        one the run would do anyway, and the module is then cached under its
        package-unique name.
        """
        overridden = set(executor_overrides or {})
        for process in processes:
            if not isinstance(process, Mapping) or str(process.get("id")) in overridden:
                continue
            reference = executor_code_reference(process)
            if reference and _package_reference_parts(reference) is not None:
                _load_package_callable(build_path, reference)
        unpinned = sorted(
            str(process.get("id"))
            for process in processes
            if isinstance(process, Mapping)
            and executor_code_reference(process)
            and str(process.get("id")) not in overridden
            and not _executor_code_source_digest(
                str(executor_code_reference(process)),
                build_path,
                process_id=str(process.get("id")),
            )
        )
        if unpinned:
            raise ValueError(
                f"RUN_CODE_UNPINNED: run '{run.get('id')}' would run study code whose source "
                f"could not be located for {', '.join(unpinned)}; make the module importable "
                "from a file, or supply the executor directly"
            )

    def _check_marked_executors_supplied(
        self, run: Mapping[str, Any], executor_overrides: Mapping[str, Any] | None
    ) -> None:
        """Refuse a run that does not supply an executor its build marks for run time.

        A ``deterministic`` process may carry ``supplied_at_run_time: true``: the
        author's statement that the run supplies the callable through
        ``executor_overrides``. Nothing else supplies it. A run without the
        override would use the mode's own executor, which returns ``{}``, and
        every declared output and effect would silently not happen.

        A run under a replay plan is exempt (d110): its record carries
        ``replay_of``, which only ``replay_run`` writes, and replay executes
        from recorded invocations. Every other execution is checked here, in the
        preflight every path reaches before the run changes.
        """
        if str(run.get("replay_of") or ""):
            return
        build_ref = run.get("build") or run.get("build_path")
        if not build_ref:
            return
        processes_path = self.resolve_path(build_ref) / "processes.json"
        if not processes_path.is_file():
            return
        overridden = set(executor_overrides or {})
        unsupplied = sorted(
            process_id
            for process_id in _marked_process_ids(json.loads(processes_path.read_text()))
            if process_id not in overridden
        )
        if unsupplied:
            raise ValueError(
                f"RUN_EXECUTOR_NOT_SUPPLIED: run '{run.get('id')}' was not supplied an "
                f"executor for {', '.join(unsupplied)}, which the build marks "
                "supplied_at_run_time; supply each through executor_overrides"
            )

    def _check_executor_code_unchanged(self, run: Mapping[str, Any]) -> None:
        """Refuse to continue a run whose study code changed since it was frozen.

        A resumed run would otherwise finish under different distribution,
        settlement or selection rules while its manifest still records the
        code it started with.
        """
        manifest = run.get("manifest")
        build_ref = run.get("build") or run.get("build_path")
        frozen = manifest.get("executor_code") if isinstance(manifest, Mapping) else None
        if not isinstance(frozen, Mapping) or not frozen or not build_ref:
            return
        processes = json.loads((self.resolve_path(build_ref) / "processes.json").read_text())
        changed = _changed_executor_code(
            frozen, _executor_code_identity(processes, self.resolve_path(build_ref))
        )
        if changed:
            raise ValueError(
                f"RUN_CODE_CHANGED: run '{run['id']}' was frozen against different study "
                f"code for {', '.join(changed)}; restore that code or start a new run"
            )

    def _check_used_extensions_unchanged(self, run: Mapping[str, Any]) -> None:
        """Refuse to continue a run whose used extension code changed or is gone.

        The extension check reads the run's own frozen manifest. A replay
        child's manifest is its own, so resuming a paused child compares the
        extension record the child froze when it first ran, as a resume of the
        source would. Called in the preflight, before the run changes status.
        """
        manifest = run.get("manifest")
        build_ref = run.get("build") or run.get("build_path")
        used = _used_extension_ids(self.resolve_path(build_ref) if build_ref else None)
        changed = _changed_used_extensions(manifest, used, self._extensions)
        if changed:
            details = ", ".join(
                f"{extension_id} {reason}" for extension_id, reason in changed.items()
            )
            raise ValueError(
                f"RUN_CODE_CHANGED: run '{run['id']}' was frozen against used extensions "
                f"that no longer match: {details}; restore them or start a new run"
            )

    def validate_execution_options(
        self,
        run: Mapping[str, Any],
        *,
        max_concurrency: int | Mapping[str, int] | None = None,
    ) -> int | dict[str, int] | None:
        """Check a run's execution options without touching the run (CON-003).

        Shared by ``execute_run`` and by callers, such as the CLI, that must refuse
        a bad value before creating the run it would apply to. ``run`` may be a
        stored run or the payload a run is about to be created from.
        """
        override = _concurrency_override(max_concurrency)
        if isinstance(override, dict) and override:
            self._check_override_profiles(run, override)
        return override

    def _check_override_profiles(self, run: Mapping[str, Any], override: Mapping[str, int]) -> None:
        """Refuse a per-profile override that could not affect the run.

        A key is read only as a local profile id: the id ``_runtime_profile``
        resolves each compiled model the run's processes call to. A key that is a
        used model's compiled id, bound to a profile with another id, is refused
        with that profile id, because the compiled-model and local-profile
        namespaces are independent and only the profile id means anything here.
        """
        build_ref = run.get("build") or run.get("build_path")
        compiled_ids: dict[str, str] = {}
        if build_ref:
            build_path = self.resolve_path(build_ref)
            compiled: dict[str, Mapping[str, Any]] = {}
            profiles_path = build_path / "model_profiles.json"
            if profiles_path.is_file():
                compiled = {
                    str(profile["id"]): profile
                    for profile in json.loads(profiles_path.read_text())
                    if isinstance(profile, dict) and profile.get("id")
                }
            processes_path = build_path / "processes.json"
            if processes_path.is_file():
                for process in json.loads(processes_path.read_text()):
                    binding = process.get("executor") if isinstance(process, dict) else None
                    model_id = binding.get("model_profile") if isinstance(binding, dict) else None
                    if isinstance(model_id, str) and model_id in compiled:
                        compiled_ids[model_id] = self._runtime_profile_id(
                            model_id, compiled[model_id]
                        )
        used_profiles = set(compiled_ids.values())
        stray = sorted(set(override) - used_profiles)
        if not stray:
            return
        obsolete = [key for key in stray if key in compiled_ids]
        if obsolete:
            details = ", ".join(f"'{key}' -> '{compiled_ids[key]}'" for key in obsolete)
            raise ValueError(
                "MAX_CONCURRENCY: override key(s) name compiled model ids, not the local "
                f"model profile ids a process calls: {details}; use the profile id instead"
            )
        raise ValueError(
            "MAX_CONCURRENCY: override names local model profiles no process in this "
            f"run's build uses, so it would have no effect: {', '.join(stray)}"
        )

    def _effective_concurrency(
        self,
        model_profiles: Mapping[str, Mapping[str, Any]],
        override: int | Mapping[str, int] | None,
    ) -> dict[str, dict[str, Any]]:
        """The concurrency each local model profile runs at in this execution, and why.

        The limit, the override and the record are keyed by the local profile id
        ``_runtime_profile_id`` resolves each compiled model to, so a model bound
        through ``endpoint_ref`` runs at its profile's limit rather than at 1.
        """
        resolved: dict[str, dict[str, Any]] = {}
        for model_id in sorted(model_profiles):
            profile_id = self._runtime_profile_id(str(model_id), model_profiles[model_id])
            if profile_id in resolved:
                # Two compiled models bound to one profile give one entry.
                continue
            if isinstance(override, int):
                resolved[profile_id] = {"max_concurrency": override, "source": "override"}
                continue
            if isinstance(override, Mapping) and profile_id in override:
                resolved[profile_id] = {
                    "max_concurrency": int(override[profile_id]),
                    "source": "override",
                }
                continue
            try:
                configured = self._full_model_profile(profile_id)
            except KeyError:
                # An unresolvable profile is the preflight's to refuse; a model
                # no process calls must not make concurrency resolution raise.
                continue
            resolved[profile_id] = {
                "max_concurrency": int(configured.get("max_concurrency", 1)),
                "source": "profile",
            }
        return resolved

    def _dispatch_run(
        self,
        run_id: str,
        run: Mapping[str, Any],
        *,
        executor_overrides: Mapping[str, Any] | None = None,
        max_concurrency: int | Mapping[str, int] | None = None,
        resumed_from: str | None = None,
        failure: dict[str, Any] | None = None,
        _attempt_grants: Mapping[str, int] | None = None,
    ) -> dict[str, Any]:
        """Dispatch a claimed run's processes under its recorded seed scheme.

        The scheme comes from ``_resolve_seed_scheme``: ``seed_scheme`` from the
        run's frozen manifest, or, when a manifest written before the scheme
        was recorded has no such key, the side of ``SEED_SCHEME_CUTOFF`` its
        ``generated_at`` falls on. It is passed to the one ``controller.run``
        call every way of executing a run meets, so a resumed or replayed old
        run draws its old seeds and a run started now draws current ones.
        """
        cancel_event = threading.Event()
        failure = failure if failure is not None else {}

        def _status_provider() -> str:
            lease = self._leases.get(run_id)
            if lease is not None and lease.lost.is_set():
                # Another process took the run over after this one stopped
                # renewing its lease: stop, and leave the run's status to it.
                cancel_event.set()
                return "lease_lost"
            status = str(self.get_run(run_id).get("status", "running"))
            if status in {"cancelled", "paused"}:
                cancel_event.set()
            return status

        processes: list[Mapping[str, Any]] = []
        policies: dict[str, Any] = {
            "private": {"allow": []},
            "public": {"allow": []},
            "none": {"allow": []},
        }
        state_schema: dict[str, type | tuple[type, ...]] = {}
        initial_state: dict[str, Any] = {}
        artifact_catalog: dict[str, Any] = {}
        build_ref = run.get("build") or run.get("build_path")
        if build_ref:
            build_path = self.resolve_path(build_ref)
            StudyCompiler.verify_build(build_path)
            processes = json.loads((build_path / "processes.json").read_text())
            self._check_executor_code_pinned(run, processes, executor_overrides, build_path)
            model_profiles_path = build_path / "model_profiles.json"
            model_profiles = {
                profile["id"]: profile
                for profile in (
                    json.loads(model_profiles_path.read_text())
                    if model_profiles_path.is_file()
                    else []
                )
            }
            prompts_path = build_path / "prompt_templates.json"
            prompt_templates = (
                json.loads(prompts_path.read_text()) if prompts_path.is_file() else {}
            )
            configured_policies = json.loads((build_path / "context_policies.json").read_text())
            if isinstance(configured_policies, list):
                policies.update(
                    {
                        item["id"]: item
                        for item in configured_policies
                        if isinstance(item, dict) and isinstance(item.get("id"), str)
                    }
                )
            state_model = json.loads((build_path / "state_model.json").read_text())
            for state in state_model:
                if not isinstance(state, dict) or not state.get("id"):
                    continue
                field = str(state["id"])
                declared_type = str(state.get("value_type", "object"))
                if declared_type not in _STATE_TYPES:
                    raise ValueError(
                        f"STATE_VALUE_TYPE: state '{field}' declares unknown value_type "
                        f"'{declared_type}'; expected one of {sorted(_STATE_TYPES)}"
                    )
                state_schema[field] = _STATE_TYPES[declared_type]
                if state.get("initial") is not None:
                    initial_state[field] = state["initial"]
            artifact_entries = json.loads((build_path / "artifact_catalog.json").read_text())
            artifact_catalog = {
                str(entry["id"]): entry
                for entry in artifact_entries
                if isinstance(entry, dict) and entry.get("id")
            }
            schemas_path = build_path / "schemas.json"
            schema_catalog = json.loads(schemas_path.read_text()) if schemas_path.is_file() else {}
            init_path = build_path / "initialization.json"
            if init_path.is_file():
                initialization = json.loads(init_path.read_text())
                if (
                    isinstance(initialization, dict)
                    and str(initialization.get("mode", "")) == "empirical"
                ):
                    # A run may name its own world: the package declares the
                    # assets and their provenance, the run chooses among them.
                    chosen = run.get("initialization")
                    data_ref = str(
                        (chosen or {}).get("data_source")
                        if isinstance(chosen, Mapping)
                        else initialization.get("data_source", "")
                    )
                    field = str(initialization.get("state_field", "population"))
                    # Enforced here as well as when a protocol resolves its
                    # worlds: a run created directly carries an initialization
                    # that never passed through that path.
                    asset = (build_path / data_ref).resolve()
                    if not asset.is_relative_to(build_path.resolve()) or not asset.is_file():
                        raise ValueError(
                            f"RUN_INITIALIZATION: '{data_ref}' is not an asset of the build this "
                            "run names; a run may only be seeded from the package's own data"
                        )
                    initial_state[field] = _load_empirical_data(asset, data_ref)

            protocol = json.loads((build_path / "protocol.json").read_text())

        executors = self._build_executors(
            build_path if build_ref else None,
            processes,
            schema_catalog if build_ref else {},
            model_profiles if build_ref else {},
            prompt_templates if build_ref else {},
            overrides=executor_overrides,
            cancel_event=cancel_event,
        )
        registry = ExecutorRegistry(executors)
        concurrency_by_process: dict[str, int] = {}
        execution_recorded = False
        if build_ref and (model_profiles or resumed_from):
            model_concurrency = self._effective_concurrency(model_profiles, max_concurrency)
            # Recorded beside the manifest, not in it: how many calls ran at once
            # is operational, and a resumed run may use a different value without
            # becoming a different experiment (CON-003).
            self.persistence.record_run_execution(
                run_id,
                {
                    "started_at": datetime.now(UTC).isoformat(),
                    "model_concurrency": model_concurrency,
                    **({"resumed_from_status": resumed_from} if resumed_from else {}),
                },
            )
            execution_recorded = True
            failure["_execution_recorded"] = True
            for process in processes:
                binding = process.get("executor")
                model_id = binding.get("model_profile") if isinstance(binding, Mapping) else None
                if not isinstance(model_id, str) or model_id not in model_profiles:
                    continue
                profile_id = self._runtime_profile_id(model_id, model_profiles[model_id])
                if profile_id in model_concurrency:
                    concurrency_by_process[str(process["id"])] = int(
                        model_concurrency[profile_id]["max_concurrency"]
                    )
        state_store = StateStore(state_schema, initial_state) if build_ref else None
        artifact_store = ArtifactStore(artifact_catalog) if build_ref else None
        # The declared writes reach the one controller from the build's closure,
        # read as data by the same helper the run manifest's labels use. The
        # controller refuses a result that commits an effect its declaration
        # does not name; a process no entry binds is not in the mapping.
        declared_writes = _declared_package_writes(processes, build_path) if build_ref else {}
        # SCH-002: schema enforcement at the common output-commit boundary.
        # Every declared artifact output is validated against its declared
        # schema before any state or artifact commit, regardless of executor
        # kind (generative, rule, computational, fallback, ...).
        output_schema_validator: Callable[[str, Any], list[str]] | None = None
        commit_catalog = None
        if build_ref and schema_catalog:
            try:
                commit_catalog = PackageSchemaCatalog(schema_catalog)
            except SchemaValidationError:
                # An unusable schema catalog fails validation per request
                # through the per-executor validator; leave the boundary
                # validator unbound for such malformed builds.
                commit_catalog = None
        if commit_catalog is not None:
            catalog = commit_catalog

            # The validator resolves the schema REF directly (from the
            # executing process's output declaration); no domain-artifact
            # indirection is involved.
            def output_schema_validator(schema_ref: str, value: Any) -> list[str]:
                if schema_ref not in schema_catalog:
                    return []
                return [
                    f"{diagnostic.instance_pointer or 'root'}: {diagnostic.message}"
                    for diagnostic in catalog.validate(schema_ref, value)
                ]

        controller = RunController(
            Scheduler(processes),
            registry,
            ContextEngine(policies),
            persistence=self.persistence,
            state_store=state_store,
            artifact_store=artifact_store,
            status_provider=_status_provider,
            output_schema_validator=output_schema_validator,
            max_concurrency=concurrency_by_process,
            cancel_event=cancel_event,
            attempt_grants=_attempt_grants,
            declared_writes=declared_writes,
        )
        try:
            # Randomness derives from the ROOT source's experiment,
            # condition and replication — never from a replay child's own
            # (possibly empty) experiment id or a derived branch condition id.
            # The intervention (effective) condition is still supplied as the
            # invocation input; only the seed inputs are root-inherited.
            randomness = self._randomness_inputs(run)
            controller.run(
                run_id,
                experiment_id=randomness["experiment_id"],
                condition_id=randomness["condition_id"],
                replication=randomness["replication"],
                seed_identity=randomness["run_id"],
                seed_scheme=self._resolve_seed_scheme(run),
                phase_start=int(protocol.get("time_model", {}).get("start") or 0)
                if build_ref
                else 0,
                phase_end=(
                    int(protocol.get("time_model", {}).get("end"))
                    if build_ref and isinstance(protocol.get("time_model", {}).get("end"), int)
                    else None
                ),
                terminal_phase=(
                    int(protocol.get("time_model", {}).get("end"))
                    if build_ref and isinstance(protocol.get("time_model", {}).get("end"), int)
                    else None
                ),
                # A cap on events is a guard against runaway spend, not a
                # statement about the design, so the run sets it and the package
                # does not. It rides on the run record like the world does.
                max_events=(
                    int(run["max_events"]) if isinstance(run.get("max_events"), int) else None
                ),
                condition=dict(run.get("condition", {"id": run.get("condition_id", "base")})),
                matching=dict(protocol.get("matching", {})) if build_ref else {},
            )
        except Exception as exc:
            if execution_recorded:
                self._record_execution_outcome(run_id, controller)
            latest = self.get_run(run_id)
            failure["_handled"] = True
            if latest["status"] == "running":
                self._record_started_run_failure(
                    run_id,
                    latest,
                    exc,
                    controller=controller,
                    failure=failure,
                    append_segment=not execution_recorded,
                )
            raise
        # A run cut short by its event cap must say so even when nothing else
        # about the execution was worth recording.
        if execution_recorded or controller.budget_exhausted or controller.pause_reason:
            self._record_execution_outcome(run_id, controller)
        self._record_process_instances(run_id, controller)
        if getattr(controller, "lease_lost", False) and getattr(
            controller, "stopped_with_work_remaining", True
        ):
            # A lease lost in the final phase, after the controller committed
            # every declared turn, left the run 'running' with a complete
            # record: execute_protocol reported a finished cell as failed, and a
            # later resume was refused with RUN_ALREADY_EXECUTING naming a
            # process that was not running. The raise is for a run that still
            # had work to do -- the case its own message describes.
            raise ValueError(
                f"RUN_LEASE_LOST: run '{run_id}' was taken over by another process after "
                "this one stopped renewing its lease; this execution stopped without "
                "changing the run"
            )
        if getattr(controller, "lease_lost", False):
            # The work is done and the record is complete, so the run is settled
            # here rather than left running for an owner that has nothing to do.
            latest = self.get_run(run_id)
            if latest["status"] == "running":
                return self._settle_completed_run(run_id, latest)
            return latest
        latest = self.get_run(run_id)
        if controller.status == "cancelled":
            # The cancel that stopped the controller was usually persisted by the
            # caller already; cancelled is final, so it is not transitioned again.
            if latest["status"] == "cancelled":
                return latest
            return self.persistence.transition_run(run_id, "cancelled", latest["version"])
        if controller.status == "paused":
            if latest["status"] == "paused":
                return latest
            return self._settle_pause(run_id, latest, controller, failure)
        return self._settle_completed_run(run_id, latest)

    def _settle_completed_run(self, run_id: str, latest: Mapping[str, Any]) -> dict[str, Any]:
        """Move a run to ``completed`` in one write, with a full replay's result.

        A full replay child's comparison result is computed inside the same
        persistence transaction that writes ``completed``, so the two are never
        visible apart (Issue #333, criterion 14). A ``mismatched`` result settles
        the child ``failed`` with a ``replay_result_mismatch`` reason in that
        same transaction; every other run is settled exactly as before
        (Issue #339).
        """
        if str(latest.get("replay_of") or "") and str(latest.get("replay_mode") or "") == "full":
            source_run_id = str(latest["replay_of"])
            return self.persistence.complete_run_with_result(
                run_id,
                latest["version"],
                lambda: self._compare_replay_result(run_id, source_run_id),
                mismatch_reason=lambda result: self._replay_result_mismatch_reason(
                    source_run_id, result
                ),
            )
        return self.persistence.transition_run(run_id, "completed", latest["version"])

    def _settle_pause(
        self,
        run_id: str,
        latest: Mapping[str, Any],
        controller: Any,
        failure: dict[str, Any],
    ) -> dict[str, Any]:
        """Write the paused status and its reason in one transaction.

        A rejected write is another writer's decision: nothing more is written
        and the version is not re-read. Any other failure is followed by exactly
        one ``fail_run`` naming the pause, with no reason-less status write; when
        even that write fails, the run is left as a killed process leaves it.
        Every path here marks the failure handled, so the outer handler writes
        nothing more.
        """
        reason = getattr(controller, "pause_reason", None)
        paused_by = {
            **(dict(reason) if isinstance(reason, Mapping) else {}),
            "at": datetime.now(UTC).isoformat(),
        }
        try:
            return self.persistence.pause_run(run_id, int(latest["version"]), paused_by)
        except Exception as exc:  # noqa: BLE001 - settled below or re-raised by name
            failure["_handled"] = True
            if str(exc).startswith(("EXPECTED_VERSION", "RUN_TRANSITION")):
                raise RuntimeError(
                    f"RUN_PAUSE_NOT_RECORDED: run '{run_id}' paused "
                    f"{self._pause_description(paused_by)}, but another writer changed the run "
                    "before its pause could be recorded"
                ) from exc
            message = (
                f"RUN_PAUSE_NOT_RECORDED: run '{run_id}' paused "
                f"{self._pause_description(paused_by)}, but its pause could not be recorded: "
                f"{exc}"
            )
            recorded = self._failed_by(None, RuntimeError(message))
            failure.update(
                {
                    "kind": recorded["kind"],
                    "process_id": recorded["process_id"],
                    "phase": recorded["phase"],
                    "error": recorded["error"],
                    "failed_by_recorded": False,
                }
            )
            try:
                self.persistence.fail_run(
                    run_id,
                    int(latest["version"]),
                    recorded,
                    append_segment=not bool(latest.get("executions")),
                )
                failure["failed_by_recorded"] = True
            except Exception as unrecorded:  # noqa: BLE001 - the storage limit
                limit = (
                    f"RUN_PAUSE_NOT_RECORDED: run '{run_id}' paused "
                    f"{self._pause_description(paused_by)}, and neither the pause nor the "
                    f"failure recording it could be written: {unrecorded}"
                )
                limit_reason = self._failed_by(None, RuntimeError(limit))
                failure.update(
                    {
                        "kind": limit_reason["kind"],
                        "process_id": limit_reason["process_id"],
                        "phase": limit_reason["phase"],
                        "error": limit_reason["error"],
                    }
                )
                raise RuntimeError(limit) from unrecorded
            raise RuntimeError(message) from exc

    @staticmethod
    def _pause_description(paused_by: Mapping[str, Any]) -> str:
        """Name the pause for the error a caller reads, with its process and phase."""
        kind = paused_by.get("kind")
        if kind == "output_invalid":
            return (
                f"({kind}) on process {paused_by.get('process_id')} "
                f"at phase {paused_by.get('phase')}"
            )
        return f"({kind})"

    def _record_execution_outcome(self, run_id: str, controller: Any) -> None:
        """Add how each batched process ran, and any discarded calls (CON-013, CON-015)."""
        outcome: dict[str, Any] = {}
        if controller.execution_decisions:
            outcome["processes"] = dict(controller.execution_decisions)
        if controller.discarded_calls.get("calls"):
            outcome["discarded_calls"] = dict(controller.discarded_calls)
        if getattr(controller, "budget_exhausted", False):
            # The run stopped on its event cap rather than its declared
            # termination, and was still marked completed. Without this, a
            # truncated cell and a full one are indistinguishable in the record
            # and would be compared as though they were the same study.
            outcome["stopped_by"] = "max_events"
        # The pause reason is not written here: the paused status and its
        # ``paused_by`` are written in one transaction by ``_settle_pause``, so a
        # pause that cannot be recorded leaves nothing half-written.
        if not outcome:
            return
        try:
            if outcome.get("stopped_by") and not self.get_run(run_id).get("executions"):
                # A study with no model profiles records no execution segment,
                # and the merge below silently drops updates when there is none
                # to merge into -- losing exactly the fact that matters most.
                self.persistence.record_run_execution(
                    run_id, {"started_at": datetime.now(UTC).isoformat(), "model_concurrency": {}}
                )
            self.persistence.update_latest_run_execution(run_id, outcome)
        except Exception:  # noqa: BLE001 - operational metadata only
            # This record describes how the run executed, not what it produced;
            # failing to write it must neither mask the run's own error nor turn
            # a completed or paused run into a failed one.
            return

    def _mark_refused_cell(
        self, run_id: str, dispatched_status: str | None, exc: BaseException
    ) -> bool:
        """Mark a protocol cell refused before it started as failed, with why.

        Returns whether the write succeeded. Only a cell that was ``created``
        when dispatched is marked: a paused cell refused in preflight keeps its
        status and record. ``RUN_ALREADY_EXECUTING`` and ``OPERATIONS_BLOCKED``
        are conditions of the machine, not of the cell, so they leave it alone
        too. The single ``fail_run`` call is the only write: a write another
        writer rejects, or one that raises, leaves the cell as it was, and no
        plain ``created -> failed`` transition is attempted without the reason.
        """
        if dispatched_status != "created":
            return False
        if str(exc).startswith(("RUN_ALREADY_EXECUTING", "OPERATIONS_BLOCKED")):
            return False
        try:
            latest = self.get_run(run_id)
            if latest["status"] != "created":
                return False
            self.persistence.fail_run(
                run_id,
                int(latest["version"]),
                self._failed_by(None, exc, refused=True),
                append_segment=True,
            )
        except Exception:  # noqa: BLE001 - the refusal itself is what is raised
            return False
        return True

    def _record_started_run_failure(
        self,
        run_id: str,
        latest: Mapping[str, Any],
        exc: BaseException,
        *,
        controller: Any,
        failure: dict[str, Any],
        append_segment: bool,
    ) -> None:
        """Write why a started run failed, in the same transaction as the status.

        A rejected transition is another writer's decision: nothing is written,
        the version is not re-read, and no fallback runs. Any other failure of
        the combined write settles the run with the plain transition at the
        version read, so a run is never left ``running`` because its reason
        could not be recorded. The caller's original error is always preserved.
        """
        reason = self._failed_by(controller, exc)
        failure.update(
            {
                "kind": reason["kind"],
                "process_id": reason["process_id"],
                "phase": reason["phase"],
                "error": reason["error"],
                "failed_by_recorded": False,
            }
        )
        try:
            self.persistence.fail_run(
                run_id, int(latest["version"]), reason, append_segment=append_segment
            )
            failure["failed_by_recorded"] = True
            return
        except Exception as recording:  # noqa: BLE001 - the original error wins
            if str(recording).startswith(("EXPECTED_VERSION", "RUN_TRANSITION")):
                return
        try:
            self.persistence.transition_run(run_id, "failed", int(latest["version"]))
        except Exception:  # noqa: BLE001 - the run keeps what another writer left
            return

    def _failed_by(
        self, controller: Any, exc: BaseException, *, refused: bool = False
    ) -> dict[str, Any]:
        """The reason GENESIS records for a run it moves to ``failed``.

        The process fields come from the attempt the controller says failed;
        ``run_error`` covers a failure the controller did not tie to an attempt,
        and ``refused`` a protocol cell ``execute_run`` refused before it
        started. The error is GENESIS's own text: a provider's body is dropped, a
        schema failure names its count and event instead of quoting the output,
        and every other error is the recorded one, cut to 300 characters.
        """
        at = datetime.now(UTC).isoformat()
        source = getattr(controller, "failure_reason", None) if controller is not None else None
        if not refused and isinstance(source, Mapping) and source.get("kind") == "process_failed":
            return {
                "kind": "process_failed",
                "process_id": source.get("process_id"),
                "actors": list(source.get("actors") or []),
                "phase": source.get("phase"),
                "invocation_id": source.get("invocation_id"),
                "attempt": source.get("attempt"),
                "event_id": source.get("event_id"),
                "error": self._failed_by_error(source),
                "at": at,
            }
        error = str(exc)
        if error.startswith("PROVIDER_"):
            error = _own_words(error)
        return {
            "kind": "refused" if refused else "run_error",
            "process_id": None,
            "actors": None,
            "phase": None,
            "invocation_id": None,
            "attempt": None,
            "event_id": None,
            "error": error[:300],
            "at": at,
        }

    @staticmethod
    def _failed_by_error(source: Mapping[str, Any]) -> str:
        raw = str(source.get("error") or "")
        code = str(source.get("code") or "")
        if raw.startswith("PROVIDER_"):
            return _own_words(raw)
        if code == "OUTPUT_VALIDATION_FAILED" or raw.startswith("OUTPUT_VALIDATION_FAILED"):
            attempt = int(source.get("attempt") or 0)
            limit = int(source.get("attempt_limit") or attempt)
            count = int(source.get("validation_errors") or 0)
            event_id = str(source.get("event_id") or "")
            detail = f"{count} validation error{'s' if count != 1 else ''}"
            return (
                f"OUTPUT_VALIDATION_FAILED: {detail} on attempt {attempt} of {limit}; "
                f"the details are in event {event_id}"
            )[:300]
        return raw[:300]

    def _record_process_instances(self, run_id: str, controller: Any) -> None:
        """Persist ProcessInstance rows derivable from dispatch/commit logs (AW-15)."""
        statuses = {
            str(entry.get("invocation_id")): "failed"
            if entry.get("status") == "failed"
            else "committed"
            for entry in controller.commit_log
        }
        rows = []
        for entry in controller.dispatch_log:
            invocation_id = str(entry.get("invocation_id"))
            rows.append(
                {
                    "id": invocation_id,
                    "run_id": run_id,
                    "process_id": str(entry.get("process_id")),
                    "phase": int(entry.get("phase", 0)),
                    "attempt": int(entry.get("attempt", 1)),
                    "status": statuses.get(invocation_id, "dispatched"),
                }
            )
        if rows:
            self.persistence.record_process_instances(run_id, rows)

    @staticmethod
    def _model_call_bound(build_path: Path, *, data_source: str | None = None) -> dict[str, Any]:
        """Model calls per run, per model profile: the worst case and first success.

        ``per_run`` is the worst case. Each generative or semantic-evaluator
        process counts its actor invocations x the rounds it can fire in x
        ``retry_policy.max_attempts`` x the calls an attempt may send: one, or
        ``1 + max_repairs`` (the model profile's, default 1) when its output has
        a schema to repair against.
        ``expected_per_run`` is the same count with one attempt and one send per
        invocation in each round the process fires: invocations x rounds. Both
        maps have the same profile keys and the same ``None`` entries.
        ``data_source`` is the world a run is given in place of the package's
        own population; its actors are counted from that.
        A process whose actors depend on what the run produces (a ``per``
        selector, or a selector empty at the starting state) cannot be counted
        beforehand: its profile is ``None`` in both maps and the process is
        listed under ``unbounded``. Provider-level HTTP retries are not counted,
        and neither are extra occurrences a ``schedule`` effect may request at
        run time.
        """
        processes = json.loads((build_path / "processes.json").read_text())
        protocol = json.loads((build_path / "protocol.json").read_text())

        def read(name: str, default: Any) -> Any:
            path = build_path / name
            return json.loads(path.read_text()) if path.is_file() else default

        # The runtime takes the run's rounds from start/end whatever the
        # time_model type, so this does too.
        time_model = protocol.get("time_model") or {}
        start, end = time_model.get("start") or 0, time_model.get("end")
        # The starting state of the package's own population; a run may pick another world.
        state = {
            str(item["id"]): item["initial"]
            for item in read("state_model.json", [])
            if isinstance(item, dict) and item.get("id") and item.get("initial") is not None
        }
        init = read("initialization.json", {})
        if isinstance(init, dict) and (init.get("mode") == "empirical" or data_source):
            ref = str(data_source or init.get("data_source", ""))
            asset = (build_path / ref).resolve()
            if asset.is_relative_to(build_path.resolve()) and asset.is_file():
                state[str(init.get("state_field", "population"))] = _load_empirical_data(asset, ref)
        written = {
            str(effect.get("field") if isinstance(effect, Mapping) else effect)
            for process in processes
            for effect in process.get("state_effects") or []
        }
        repairs = {
            str(item["id"]): int(item.get("max_repairs", 1))
            for item in read("model_profiles.json", [])
            if isinstance(item, dict) and item.get("id")
        }
        per_run: dict[str, int | None] = {}
        expected_per_run: dict[str, int | None] = {}
        unbounded: list[dict[str, str]] = []
        for process in processes:
            executor = process.get("executor")
            executor = executor if isinstance(executor, Mapping) else {}
            profile = executor.get("model_profile")
            if executor.get("mode") not in {"generative", "semantic-evaluator"} or not profile:
                continue
            profile = str(profile)
            reason = None
            actors = process.get("actors")
            if not isinstance(end, int):
                reason = "the protocol declares no integer time_model.end"
            elif isinstance(actors, Mapping) and actors.get("per") is not None:
                reason = "its actors fan out per records the run itself produces (actors.per)"
            elif (
                isinstance(actors, Mapping)
                and actors.get("source")
                and str(actors["source"]).split(".")[0] in written
            ):
                # Counted at the start, the set could grow as the run writes it.
                reason = f"its actors are drawn from state the run writes ({actors['source']})"
            else:
                try:
                    invocations = len(expand_actor_instances(process, state))
                except ValueError as exc:
                    invocations, reason = 0, f"its actors cannot be expanded: {exc}"
                if reason is None and invocations == 0:
                    reason = "its actor selector matches nothing in the starting state"
            if reason is not None:
                per_run[profile] = None
                expected_per_run[profile] = None
                unbounded.append(
                    {"process": str(process.get("id")), "model_profile": profile, "reason": reason}
                )
                continue
            trigger = process.get("trigger")
            trigger = trigger if isinstance(trigger, Mapping) else {}
            first = max(int(process.get("phase", trigger.get("phase", 0))), start)
            # As the Scheduler decides it: without `repeat`, a process runs once per run.
            repeats = bool(process.get("repeat", trigger.get("repeat", False)))
            assert isinstance(end, int)  # unbounded above otherwise
            rounds = max(end - first + 1, 0) if repeats else int(first <= end)
            attempts = (process.get("retry_policy") or {}).get("max_attempts", 1)
            outputs = process.get("outputs")
            schema_bound = executor.get("mode") == "semantic-evaluator" or (
                isinstance(outputs, list)
                and bool(outputs)
                and isinstance(outputs[0], Mapping)
                and isinstance(outputs[0].get("schema_ref"), str)
            )
            sends = 1 + repairs.get(profile, 1) if schema_bound else 1
            if profile in per_run and per_run[profile] is None:
                continue
            per_run[profile] = (per_run.get(profile) or 0) + invocations * rounds * attempts * sends
            expected_per_run[profile] = (expected_per_run.get(profile) or 0) + invocations * rounds
        return {
            "per_run": per_run,
            "expected_per_run": expected_per_run,
            "unbounded": unbounded,
        }

    def execute_protocol(
        self,
        run_id: str,
        *,
        replications: int | None = None,
        initializations: list[Mapping[str, Any] | str] | None = None,
        only_conditions: list[str] | None = None,
        max_events: int | None = None,
        plan_only: bool = False,
        executor_overrides: Mapping[str, Any] | None = None,
        parallel: bool = False,
        max_workers: int = 4,
        worker_kind: str | None = None,
        max_concurrency: int | Mapping[str, int] | None = None,
    ) -> dict[str, Any]:
        """Expand worlds x conditions x replications into runs (REP-004, AW-13).

        The build fixes what the study *is*: its condition space, its matching
        policy, its streams. How much of it to realise is an execution decision
        and is made here -- how many draws per world, how many worlds, and which
        conditions to run now. That keeps the build digest meaning one study
        rather than one sample size, and lets a study be extended later with
        more draws against the identical build.

        Both multipliers are inert unless asked for: one world, one draw.
        ``plan_only`` returns the arithmetic without dispatching anything.

        The template run must reference a compiled build. Runs are dispatched
        sequentially by default; ``parallel`` dispatches through a bounded
        worker pool (backpressure) with the persistence coordinator as the
        sole writer.
        """
        template = self.get_run(run_id)
        build_ref = template.get("build") or template.get("build_path")
        if not build_ref:
            raise ValueError("RUN_PROTOCOL: the template run must reference a build")
        build_path = self.resolve_path(build_ref)
        # Runs recorded before build references were normalised still hold the
        # relative spelling, which the experiment FK cannot resolve.
        build_ref = str(build_path)
        protocol = json.loads((build_path / "protocol.json").read_text())
        protocol_hash = hashlib.sha256(
            json.dumps(protocol, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        # A build compiled before these moved to the run still carries them, and
        # nothing reads them any more: such a build would quietly run one draw
        # instead of the N it declares, and uncapped where it declared a cap.
        # Say so rather than silently ignoring what the package states.
        _refuse_retired_protocol_settings(protocol)
        conditions = expand_protocol_conditions(protocol)
        if isinstance(only_conditions, str):
            # One condition id. Iterated as given, a string was read letter by
            # letter: "abcdef" reported unknown conditions a, b, c, d, e, f.
            only_conditions = [only_conditions]
        if only_conditions is not None:
            if not only_conditions:
                # Read as "run nothing", it dispatched nothing and reported
                # completed, exactly as a finished study does. The empty world
                # list is refused for the same reason.
                raise ValueError(
                    "RUN_PROTOCOL: only_conditions is empty; omit it to run every "
                    "declared condition"
                )
            wanted = {str(item) for item in only_conditions}
            unknown = wanted - {str(item.get("id")) for item in conditions}
            if unknown:
                raise ValueError(
                    f"RUN_PROTOCOL: unknown condition(s) {', '.join(sorted(unknown))}; "
                    f"the protocol declares {', '.join(str(c.get('id')) for c in conditions)}"
                )
            conditions = [item for item in conditions if str(item.get("id")) in wanted]
        # How many draws, and of how many worlds, are execution decisions: they
        # say how much of the study to realise, not what the study is. Neither
        # multiplies unless asked for, and the package has no say -- a protocol
        # carrying a count is refused at compile time, not honoured here.
        draws = 1 if replications is None else int(replications)
        if draws < 1:
            raise ValueError("RUN_PROTOCOL: replications must be at least 1")
        max_events = _validated_max_events(max_events, "RUN_PROTOCOL")
        # Refused here, before any cell exists. Each cell's execute_run checks it
        # too, but only after the protocol has created every run, so a bad
        # per-profile override left a set of runs behind it; and the HTTP route
        # accepted only the integer form, so the per-profile limit the execute
        # and resume routes and the CLI all take could not be set at all.
        max_concurrency = self.validate_execution_options(
            {"build": build_ref}, max_concurrency=max_concurrency
        )
        worlds = _resolve_initializations(initializations, build_path)
        plan = {
            "experiment_id": run_id,
            "build": str(build_ref),
            # The default world is an internal sentinel, not a name a researcher
            # chose; reporting it verbatim made the plan read as if the study
            # had a world called '__package__'.
            "worlds": [
                "the population the package carries"
                if world["id"] == _DEFAULT_WORLD
                else world["id"]
                for world in worlds
            ],
            "conditions": [str(item.get("id")) for item in conditions],
            "replications": draws,
            "runs": len(worlds) * len(conditions) * draws,
            "max_events": int(max_events) if max_events is not None else None,
        }
        missing = self._missing_credentials(template, executor_overrides)
        if plan_only:
            # Each world is counted from its own population; the cells of a world
            # all run it, so the total multiplies that world's bound.
            bounds = [
                self._model_call_bound(
                    build_path,
                    data_source=None if world["id"] == _DEFAULT_WORLD else world["data_source"],
                )
                for world in worlds
            ]
            cells = len(conditions) * draws
            per_run: dict[str, int | None] = {}
            total: dict[str, int | None] = {}
            expected_per_run: dict[str, int | None] = {}
            expected_total: dict[str, int | None] = {}
            unbounded: list[dict[str, str]] = []
            for bound in bounds:
                unbounded.extend(item for item in bound["unbounded"] if item not in unbounded)
                for profile, calls in bound["per_run"].items():
                    if calls is None or per_run.get(profile, 0) is None:
                        per_run[profile] = total[profile] = None
                        continue
                    per_run[profile] = max(per_run.get(profile) or 0, calls)
                    total[profile] = (total.get(profile) or 0) + calls * cells
                for profile, calls in bound["expected_per_run"].items():
                    if calls is None or expected_per_run.get(profile, 0) is None:
                        expected_per_run[profile] = expected_total[profile] = None
                        continue
                    expected_per_run[profile] = max(expected_per_run.get(profile) or 0, calls)
                    expected_total[profile] = (expected_total.get(profile) or 0) + calls * cells
            # The multiplication is reported before it is paid for, rather than
            # inferred afterwards from the bill -- and planning writes nothing,
            # so asking what a choice would cost does not commit to it.
            return {
                **plan,
                "status": "planned",
                "runs_planned": plan["runs"],
                "credentials_missing": [profile for profile, _ in missing],
                "model_calls": {
                    "per_run": per_run,
                    "total": total,
                    "expected_per_run": expected_per_run,
                    "expected_total": expected_total,
                    "unbounded": unbounded,
                    "note": (
                        "per_run and total are the worst case: every retry attempt and "
                        "schema repair is spent. expected_per_run and expected_total "
                        "assume every attempt succeeds first time. Neither pair counts "
                        "provider-level HTTP retries or occurrences a schedule effect "
                        "adds at run time."
                    ),
                },
            }
        # Before any cell exists: each cell's own preflight would find it only
        # after the protocol had created every run.
        self._refuse_missing_credentials(missing)
        try:
            self.persistence.create_experiment(
                {
                    "id": run_id,
                    "study_id": str(template.get("study_id", "")),
                    "build_ref": build_ref,
                    "protocol_hash": protocol_hash,
                    "created_at": datetime.now(UTC).isoformat(),
                }
            )
        except ValueError as exc:
            if not str(exc).startswith("ALREADY_EXISTS"):
                raise
        trial_ids: list[str] = []
        for world in worlds:
            # A world is its own experiment. Matched seeds key on the experiment
            # and deliberately exclude the condition, so this gives genuinely
            # different draws across worlds while keeping the cells within one
            # world drawn against the same dice -- which is what the contrast
            # rests on.
            experiment_id = run_id if world["id"] == _DEFAULT_WORLD else f"{run_id}-{world['id']}"
            if experiment_id != run_id:
                try:
                    self.persistence.create_experiment(
                        {
                            "id": experiment_id,
                            "study_id": str(template.get("study_id", "")),
                            "build_ref": build_ref,
                            "protocol_hash": protocol_hash,
                            "initialization": dict(world),
                            "created_at": datetime.now(UTC).isoformat(),
                        }
                    )
                except ValueError as exc:
                    if not str(exc).startswith("ALREADY_EXISTS"):
                        raise
            for condition in conditions:
                if not isinstance(condition, dict) or not condition.get("id"):
                    raise ValueError("RUN_PROTOCOL: every condition requires a stable id")
                condition_id = str(condition["id"])
                for replication in range(1, draws + 1):
                    trial_id = f"{experiment_id}-{condition_id}-{replication}"
                    payload = {
                        "id": trial_id,
                        "study_id": template.get("study_id"),
                        "build": build_ref,
                        "experiment_id": experiment_id,
                        "condition_id": condition_id,
                        "condition": dict(condition),
                        "replication": replication,
                    }
                    if world["id"] != _DEFAULT_WORLD:
                        payload["initialization_id"] = world["id"]
                        payload["initialization"] = dict(world)
                    if max_events is not None:
                        # A spend guard, so it rides on the run like the world
                        # does: two runs of one build may be capped differently
                        # without being different studies.
                        payload["max_events"] = max_events
                    try:
                        self.create_run(payload)
                    except ValueError as exc:
                        if not str(exc).startswith("ALREADY_EXISTS"):
                            raise
                        # Extending a study re-names runs that already exist,
                        # which is the point. But swallowing this also swallowed
                        # a changed world or cap: the old run was dispatched and
                        # reported as though the new settings had been applied.
                        existing = self.get_run(trial_id)
                        differs = {
                            field
                            for field in ("max_events", "initialization")
                            if (existing.get(field) or None) != (payload.get(field) or None)
                        }
                        if differs:
                            raise ValueError(
                                f"RUN_PROTOCOL: run '{trial_id}' already exists and was realised "
                                f"with a different {', '.join(sorted(differs))}; it cannot be "
                                "re-run under new settings. Use a new experiment id."
                            ) from exc
                    trial_ids.append(trial_id)

        def dispatch_one(trial_id: str) -> tuple[bool, str]:
            try:
                # Concurrent model calls within each run; how many runs execute at
                # once is max_workers. Operational, so it never enters the manifest.
                self.execute_run(
                    trial_id,
                    executor_overrides=executor_overrides,
                    max_concurrency=max_concurrency,
                    _protocol_cell=True,
                )
                run = self.get_run(trial_id)
                status = str(run["status"])
                if status == "paused":
                    paused_by = (run.get("executions") or [{}])[-1].get("paused_by") or {}
                    detail = f": {paused_by['error']}" if paused_by.get("error") else ""
                    return False, f"status=paused{detail}"
                return (status == "completed", "" if status == "completed" else f"status={status}")
            except Exception as exc:
                return False, f"{type(exc).__name__}: {exc}"

        worker_kind = str(worker_kind or ("thread" if executor_overrides else "process"))
        if parallel and max_workers > 1:
            from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

            if worker_kind == "process":
                # Executor overrides embed callables and are not picklable.
                if executor_overrides:
                    raise ValueError(
                        "RUN_PROTOCOL: process workers cannot carry executor overrides"
                    )
                from functools import partial

                worker = partial(
                    _run_trial_worker, str(self.workspace), max_concurrency=max_concurrency
                )
                from concurrent.futures.process import BrokenProcessPool

                progress = _DispatchProgress()
                # A run may already exist, completed, paused or failed, when the
                # protocol dispatches it (the ALREADY_EXISTS path). Only a status
                # that changed during this dispatch is a cell that started.
                status_at_dispatch = {
                    trial_id: str(self.get_run(trial_id).get("status")) for trial_id in trial_ids
                }

                def cells_untouched() -> bool:
                    return all(
                        str(self.get_run(trial_id).get("status")) == status_at_dispatch[trial_id]
                        for trial_id in trial_ids
                    )

                try:
                    with ProcessPoolExecutor(max_workers=max(1, int(max_workers))) as pool:
                        outcomes = _dispatch_bounded(pool, worker, trial_ids, max_workers, progress)
                except Exception as exc:
                    if progress.returned or not cells_untouched():
                        raise
                    raise _process_pool_failed(exc) from exc
                if (
                    not progress.returned
                    and isinstance(progress.first_error, BrokenProcessPool)
                    and cells_untouched()
                ):
                    raise _process_pool_failed(progress.first_error) from progress.first_error
            else:
                with ThreadPoolExecutor(max_workers=max(1, int(max_workers))) as thread_pool:
                    outcomes = _dispatch_bounded(thread_pool, dispatch_one, trial_ids, max_workers)
        else:
            outcomes = [dispatch_one(trial_id) for trial_id in trial_ids]
        run_ids = trial_ids
        failures = {
            trial_id: diagnostic
            for trial_id, (ok, diagnostic) in zip(trial_ids, outcomes, strict=True)
            if not ok
        }
        # A cell paused because its provider could not serve it has not failed:
        # it resumes where it stopped, so it is reported apart from failures.
        paused = {
            trial_id: diagnostic
            for trial_id, diagnostic in failures.items()
            if diagnostic.startswith("status=paused")
        }
        failures = {key: value for key, value in failures.items() if key not in paused}
        failed_ids = list(failures)
        # A cell its event cap stopped is still completed, so it is reported
        # apart from failures and pauses, as the cap left it out of the results.
        capped: dict[str, list[str]] = {}
        for trial_id in run_ids:
            if trial_id in failures or trial_id in paused:
                continue
            stops = self._execution_stop_reasons(self.get_run(trial_id))
            if stops:
                capped[trial_id] = stops
        aggregates = self._cross_run_aggregates(run_ids)
        summary = {
            "experiment_id": run_id,
            "runs": run_ids,
            "failed_runs": failed_ids,
            "failures": failures,
            "paused_runs": paused,
            "capped_runs": capped,
            "aggregates": aggregates,
        }
        self.append_run_collection(run_id, "outcomes", summary)
        return {**summary, "status": "completed" if not failed_ids and not paused else "partial"}

    def _outcome_groupings(self, run_id: str) -> dict[str, tuple[str, ...]]:
        """Declared grouping keys per outcome id, from the run's pinned plan."""
        run = self.get_run(run_id)
        build_ref = run.get("build") or run.get("build_path")
        if not build_ref:
            return {}
        try:
            plan = compile_outcome_plan(self.resolve_path(build_ref))
        except (OSError, ValueError, json.JSONDecodeError):
            return {}
        groupings: dict[str, tuple[str, ...]] = {}
        for definition in plan.get("outcomes", []):
            if not isinstance(definition, Mapping) or not definition.get("id"):
                continue
            declared = definition.get("grouping", [])
            if isinstance(declared, str):
                declared = [declared]
            groupings[str(definition["id"])] = tuple(
                str(name) for name in declared if isinstance(name, str)
            )
        return groupings

    @staticmethod
    def _execution_stop_reasons(trial: Mapping[str, Any]) -> list[str]:
        """The ``stopped_by`` values a run's executions record, in order.

        A run its event cap stopped is still ``completed``, so its status cannot
        tell a full cell from a truncated one; the stops it recorded can.
        Reading every execution, not only the latest, keeps this agreeing with
        ``export_experiment``'s ``complete``.
        """
        return [
            str(item["stopped_by"])
            for item in (trial.get("executions") or [])
            if item.get("stopped_by")
        ]

    def _cross_run_aggregates(self, run_ids: list[str]) -> list[dict[str, Any]]:
        """Summarize one measure across realizations OF THE SAME GROUP.

        Outcome rows carry their declared grouping keys (condition, phase, ...).
        Pooling every row of an outcome into one mean mixed distinct
        experimental conditions and phases into a single number, which is
        exactly the conflation cross-realization stability must avoid. Values
        are therefore grouped by their declared keys, and each group reports
        dispersion alongside the mean so within-configuration variation is
        visible rather than averaged away.

        The group always includes the run's condition, experiment and condition
        factors, so conditions are never pooled even when the outcome declares
        no grouping. ``*_missing`` fields are counts, not measures: each measure
        carries the sum of its paired count as ``missing``.
        """
        # Reserved row keys are identity/annotation, not measures or groupings.
        reserved = {"outcome_id", "run_id"}
        collected: dict[tuple[Any, ...], dict[str, Any]] = {}
        for trial_id in run_ids:
            declared_groupings = self._outcome_groupings(trial_id)
            trial = self.get_run(trial_id)
            # A cell that failed or paused stopped part-way; its numbers are not a result.
            if trial.get("status") != "completed":
                continue
            # A cell its event cap stopped is completed, but a truncated one too.
            if self._execution_stop_reasons(trial):
                continue
            cell = {
                "condition_id": trial.get("condition_id"),
                "experiment_id": trial.get("experiment_id"),
                "factors": (trial.get("condition") or {}).get("factors") or {},
            }
            for row in self.evaluate_outcomes(trial_id):
                outcome_id = str(row.get("outcome_id", ""))
                group_names = declared_groupings.get(outcome_id, ())
                grouping = {
                    **{name: row.get(name) for name in group_names if name in row},
                    **cell,
                }
                measures = {
                    key: value
                    for key, value in row.items()
                    if key not in reserved
                    and not key.endswith("_missing")
                    and key not in grouping
                    and not key.startswith("group_")
                    and isinstance(value, (int, float))
                    and not isinstance(value, bool)
                }
                group_key = tuple(
                    sorted(
                        (str(k), json.dumps(v, default=str, sort_keys=True))
                        for k, v in grouping.items()
                    )
                )
                for field, value in measures.items():
                    entry = collected.setdefault(
                        (outcome_id, field, group_key),
                        {
                            "outcome_id": outcome_id,
                            "field": field,
                            "group": dict(grouping),
                            "values": [],
                            "missing": 0,
                        },
                    )
                    entry["values"].append(float(value))
                    # The count of absent values paired with this measure
                    # (phase_count -> phase_missing).
                    entry["missing"] += int(row.get(f"{field.rpartition('_')[0]}_missing", 0))
        aggregates: list[dict[str, Any]] = []
        for _key, entry in sorted(collected.items(), key=lambda item: str(item[0])):
            values = entry.pop("values")
            aggregates.append(
                {
                    **entry,
                    "runs": len(values),
                    "mean": float(sum(values) / len(values)) if values else None,
                    "stdev": float(statistics.stdev(values)) if len(values) > 1 else 0.0,
                    "min": min(values) if values else None,
                    "max": max(values) if values else None,
                }
            )
        return aggregates

    # Event fields retained as evidence but never read by any analysis path.
    # ``context`` is the authorized context an invocation received; it is 62% of
    # event bytes on a real run and is consumed only by export and the trace
    # endpoints, so analysis reads project it away.
    _EVIDENCE_ONLY_EVENT_FIELDS = ("context",)

    @staticmethod
    def _plan_reads_artifact_relation(outcome_plan: Mapping[str, Any]) -> bool:
        """Whether anything in this plan reads the generic ``artifacts`` relation.

        Only the per-invocation record artifacts carry ``outputs``; a declared
        artifact carries ``value`` and is exposed under its own id instead. So
        when nothing sources from ``artifacts``, those output payloads — which
        grow with accumulated state — are never read.

        Returns True whenever the answer is not certain, so a plan shape not
        anticipated here keeps everything.
        """
        datasets = outcome_plan.get("datasets") or []
        outcomes = outcome_plan.get("outcomes") or []
        if not datasets:
            # No declared datasets: the legacy synthesis reads artifacts.
            return True
        for dataset in datasets:
            if not isinstance(dataset, Mapping):
                return True
            source = dataset.get("source") or {}
            if not isinstance(source, Mapping):
                return True
            if str(source.get("kind", "")) == "artifacts":
                return True
        for outcome in outcomes:
            if not isinstance(outcome, Mapping):
                return True
            source = outcome.get("source")
            names = source if isinstance(source, list) else [source]
            if any(str(name) == "artifacts" for name in names):
                return True
            join = outcome.get("join")
            if isinstance(join, Mapping) and "artifacts" in {
                str(join.get("left", "events")),
                str(join.get("right", "artifacts")),
            }:
                return True
        return False

    @staticmethod
    def _unused_event_fields(outcome_plan: Mapping[str, Any]) -> tuple[str, ...]:
        """Heavy event fields this plan demonstrably does not read.

        ``state_delta`` carries whole-field replacements, so it grows with the
        accumulated state and dominates memory on a long run. It is read only by
        datasets sourced from events through a ``state_delta`` path, and by the
        legacy flat-row synthesis. When a plan declares datasets and none of them
        reach into it, retaining it costs memory for nothing.

        Conservative by construction: a plan with no declared datasets keeps
        everything, because the legacy path may still read it.
        """
        datasets = outcome_plan.get("datasets") or []
        if not datasets:
            return ()
        for dataset in datasets:
            if not isinstance(dataset, Mapping):
                return ()
            source = dataset.get("source") or {}
            if not isinstance(source, Mapping) or str(source.get("kind", "")) != "events":
                continue
            path = str(source.get("path") or "")
            if not path or path.split(".", 1)[0] == "state_delta":
                return ()
        # Inspecting source paths alone was not enough: an outcome sourced from
        # events, or a dataset reaching state_delta through fields, where or
        # deduplicate_on, read it as empty once any dataset was declared.
        if GenesisService._plan_mentions(outcome_plan, "state_delta"):
            return ()
        return ("state_delta",)

    @staticmethod
    def _plan_mentions(outcome_plan: Mapping[str, Any], token: str) -> bool:
        """Whether any dataset, outcome or trace names ``token`` as a path segment."""

        def mentions(value: Any) -> bool:
            if isinstance(value, str):
                return token in value.split(".")
            if isinstance(value, Mapping):
                return any(mentions(str(key)) or mentions(item) for key, item in value.items())
            if isinstance(value, list | tuple):
                return any(mentions(item) for item in value)
            return False

        return any(
            mentions(outcome_plan.get(section) or [])
            for section in ("datasets", "outcomes", "traces")
        )

    @classmethod
    def _unused_evidence_fields(
        cls, outcome_plan: Mapping[str, Any]
    ) -> tuple[tuple[str, ...], tuple[str, ...]]:
        """Fields analysis may project away: (event fields, artifact fields).

        Recorded contexts and provider exchanges are retained as evidence and
        dominate memory, so analysis reads drop them -- but only when nothing
        in the plan names them. That no analysis path reads them used to be
        assumed, and a dataset declaring ``context.topic`` then read None from
        every row.
        """
        events = tuple(cls._unused_event_fields(outcome_plan)) + tuple(
            name
            for name in cls._EVIDENCE_ONLY_EVENT_FIELDS
            if not cls._plan_mentions(outcome_plan, name)
        )
        artifacts = tuple(
            name
            for name in cls._EVIDENCE_ONLY_ARTIFACT_FIELDS
            if not cls._plan_mentions(outcome_plan, name)
        )
        if not cls._plan_reads_artifact_relation(outcome_plan):
            artifacts += ("outputs",)
        return events, artifacts

    def trace_run(
        self, run_id: str, *, evidence: bool = True, drop: tuple[str, ...] = ()
    ) -> list[dict[str, Any]]:
        """A run's committed events.

        ``evidence=True`` (default) returns the complete record, which is what
        export and the trace endpoints must serve. ``evidence=False`` projects
        away fields no analysis path reads, so a consumer that retains the whole
        list does not also retain the recorded contexts.
        """
        run = self.get_run(run_id)
        drop = tuple(drop) + (() if evidence else self._EVIDENCE_ONLY_EVENT_FIELDS)
        excluded = set(drop)
        events = self.persistence.list_events(run_id, exclude_fields=drop)
        # Stored events are already projected; only run-level ones need it.
        events.extend(
            {key: value for key, value in event.items() if key not in excluded}
            if excluded
            else event
            for event in run.get("events", [])
        )
        return events

    # Artifact payload fields retained as evidence but never read by an
    # analysis path: the provider exchange behind a generated value. Retention
    # and export read them; outcomes, datasets and traces do not.
    _EVIDENCE_ONLY_ARTIFACT_FIELDS = ("provider_attempts", "raw_response", "parsed_response")

    def artifacts_for_run(
        self, run_id: str, *, evidence: bool = True, drop: tuple[str, ...] = ()
    ) -> list[dict[str, Any]]:
        """A run's retained artifacts.

        ``evidence=False`` projects away the provider exchange, which no
        analysis path reads and which grows with the run.
        """
        return list(self.iter_artifacts_for_run(run_id, evidence=evidence, drop=drop))

    def iter_artifacts_for_run(
        self, run_id: str, *, evidence: bool = True, drop: tuple[str, ...] = ()
    ) -> Iterator[dict[str, Any]]:
        """A run's retained artifacts, decoded and projected one at a time.

        The list form read every payload into memory and then built a second
        list of the parsed values, so both were resident at peak. Nothing that
        scans artifacts needs either list.
        """
        run = self.get_run(run_id)
        drop = tuple(drop) + (() if evidence else self._EVIDENCE_ONLY_ARTIFACT_FIELDS)
        for artifact in self.persistence.iter_artifacts(run_id):
            payload = artifact["payload"]
            try:
                value = json.loads(payload)
            except (UnicodeDecodeError, json.JSONDecodeError):
                value = payload.hex()
            if drop and isinstance(value, dict):
                for field_name in drop:
                    value.pop(field_name, None)
            yield {**artifact, "payload": value}
        # Run-level artifacts get the same projection, so what a reader sees does
        # not depend on where an artifact happens to be stored.
        for item in run.get("artifacts", []):
            payload = item.get("payload") if isinstance(item, Mapping) else None
            if drop and isinstance(payload, Mapping):
                yield {
                    **item,
                    "payload": {key: value for key, value in payload.items() if key not in drop},
                }
            else:
                yield item

    def append_run_collection(
        self, run_id: str, field: str, payload: dict[str, Any]
    ) -> dict[str, Any]:
        return self.persistence.append_run_collection(run_id, field, payload)

    def _branch_factors(
        self,
        protocol: Mapping[str, Any],
        source_condition: Mapping[str, Any],
        overrides: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Resolve effective factors after applying only branchable overrides.

        For one clean line: branchable overrides are the only changes allowed.
        """
        source_factors = dict(source_condition.get("factors") or {})
        if not overrides:
            return source_factors
        declared: dict[str, Mapping[str, Any]] = {}
        for factor in protocol.get("factors", []):
            if isinstance(factor, Mapping):
                declared[str(factor.get("id", ""))] = factor
        for key, value in overrides.items():
            factor = declared.get(str(key))
            if factor is None:
                raise ValueError(
                    f"REPLAY_CONFIGURATION_INVALID: override '{key}' is not a "
                    "declared protocol factor"
                )
            if not factor.get("branchable"):
                raise ValueError(
                    f"REPLAY_CONFIGURATION_INVALID: factor '{key}' is not declared branchable"
                )
            levels = factor.get("levels")
            if isinstance(levels, list) and isinstance(value, str) and value not in levels:
                # The CLI can only pass text, so a numeric or boolean level was
                # never matched and was refused as undeclared. Text naming exactly
                # one declared level is that level, recorded with its own type.
                spelled = [level for level in levels if _level_text(level) == value.strip().lower()]
                if len(spelled) == 1:
                    value = spelled[0]
            if isinstance(levels, list) and value not in levels:
                raise ValueError(
                    f"REPLAY_CONFIGURATION_INVALID: value '{value}' is not a declared level "
                    f"of branchable factor '{key}'"
                )
            source_factors[str(key)] = value
        return source_factors

    def replay_preview(
        self,
        run_id: str,
        *,
        mode: ReplayMode = ReplayMode.FULL,
        artifact_ids: tuple[str, ...] = (),
        boundary: str | None = None,
        overrides: dict[str, Any] | None = None,
        justification: str | None = None,
    ) -> dict[str, Any]:
        """Read-only replay preview: no provider calls, no child run.

        Returns the normalized boundary, inherited manifest facts, the applied
        factor diff for branch, evidence requirements, warnings, and a
        digest-bound execution token the execution operation must confirm.
        """
        source = self.get_run(run_id)
        build_ref = source.get("build") or source.get("build_path")
        if not build_ref:
            raise ValueError("REPLAY_SOURCE_MISSING: source run has no compiled build")
        self._validate_replay_request(mode, artifact_ids, boundary, justification, overrides)
        build_path = self.resolve_path(build_ref)
        StudyCompiler.verify_build(build_path)
        protocol = json.loads((build_path / "protocol.json").read_text())
        processes = json.loads((build_path / "processes.json").read_text())
        process_ids = {str(process["id"]) for process in processes}
        dependency_map = {
            str(process["id"]): list(process.get("dependencies", {}).get("after", []))
            for process in processes
        }
        if (
            mode in {ReplayMode.PARTIAL, ReplayMode.BRANCH}
            and boundary
            and boundary.startswith("event:")
        ):
            target_event = boundary.split(":", 1)[1]
            if not any(
                str(event.get("event_id", "")) == target_event for event in self.trace_run(run_id)
            ):
                raise ValueError(f"REPLAY_BOUNDARY: unknown source event '{target_event}'")
        normalized_boundary, phase_boundary, event_boundary, frozen_processes = (
            self._normalize_boundary(mode, boundary, process_ids, dependency_map)
        )
        source_condition = {
            "id": str(source.get("condition_id", "base")),
            "factors": dict((source.get("condition") or {}).get("factors", {})),
        }
        effective_factors = self._branch_factors(protocol, source_condition, overrides or {})
        effective_condition = dict(source_condition)
        derived = False
        if mode == ReplayMode.BRANCH:
            source_factor_map = dict(source_condition.get("factors") or {})
            diff = {
                key: value
                for key, value in effective_factors.items()
                if source_factor_map.get(key) != value
            }
            if not diff:
                raise ValueError(
                    "REPLAY_NO_EFFECTIVE_CHANGE: branch overrides produce no effective "
                    "factor change; use partial replay instead"
                )
            derived = True
            effective_condition = {
                "id": f"derived-{source_condition['id']}-branch",
                "factors": dict(effective_factors),
            }
        token_input = {
            "source_run_id": run_id,
            "mode": mode.value,
            "boundary": normalized_boundary,
            "overrides": dict(overrides or {}),
            "justification": justification or "",
            "effective_condition": effective_condition,
            "replication": int(source.get("replication", 1)),
        }
        import hashlib as _hashlib
        import json as _json

        preview_token = _hashlib.sha256(
            _json.dumps(token_input, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        warnings = []
        if derived:
            warnings.append("branch suffix regenerates with the source RNG stream identity")
        if event_boundary is not None:
            warnings.append("event boundary freezes every invocation committed before the event")
        # A phase boundary must lie within the phases actually executed by
        # the source run, and checkpoint availability depends on retained
        # recorded evidence for the prefix — not merely on a non-negative
        # integer being supplied.
        executed_phases: set[int] = set()
        recorded_outputs = bool(self._recorded_process_outputs(run_id, artifact_ids))
        checkpoint_available = False
        if phase_boundary is not None:
            if phase_boundary < 0:
                raise ValueError("REPLAY_BOUNDARY_UNSUPPORTED: phase boundary must be non-negative")
            executed_phases = {int(event.get("phase", 0)) for event in self.trace_run(run_id)}
            # A phase boundary requires actual source execution evidence.
            # An empty trace (a run that never executed) has no checkpoint at
            # any phase, and beyond the last executed phase there is nothing.
            if not executed_phases:
                raise ValueError(
                    "REPLAY_BOUNDARY_UNSUPPORTED: source run has no executed "
                    "phases; there is no checkpoint evidence for phase "
                    f"boundary {phase_boundary}"
                )
            if phase_boundary > (max(executed_phases) + 1):
                raise ValueError(
                    "REPLAY_BOUNDARY_UNSUPPORTED: phase boundary "
                    f"{phase_boundary} is beyond the source run's executed phases "
                    f"(max {max(executed_phases)}); there is no checkpoint evidence "
                    "for a boundary after the run completed"
                )
            frozen_keys = self._frozen_invocation_keys(
                run_id,
                self._recorded_process_outputs(run_id, artifact_ids),
                phase_boundary=phase_boundary,
                event_boundary=event_boundary,
            )
            checkpoint_available = bool(frozen_keys) and recorded_outputs
        if mode in {ReplayMode.PARTIAL, ReplayMode.BRANCH}:
            self._refuse_unreachable_prefix_attempts(
                run_id,
                processes,
                prefix=self._prefix_invocation_coordinates(
                    run_id,
                    phase_boundary=phase_boundary,
                    event_boundary=event_boundary,
                    frozen_processes=frozen_processes,
                ),
            )
        return {
            "source_run_id": run_id,
            "mode": mode.value,
            "boundary": normalized_boundary,
            "inherited_condition": source_condition,
            "effective_condition": effective_condition,
            "effective_factors": dict(effective_factors),
            "inherited_replication": int(source.get("replication", 1)),
            "evidence_requirements": {
                "recorded_outputs": recorded_outputs,
                "checkpoint_available": checkpoint_available,
            },
            "warnings": warnings,
            "preview_token": preview_token,
        }

    @staticmethod
    def _validate_replay_request(
        mode: ReplayMode,
        artifact_ids: tuple[str, ...],
        boundary: str | None,
        justification: str | None,
        overrides: Mapping[str, Any] | None = None,
    ) -> None:
        if overrides is not None and not isinstance(overrides, Mapping):
            # A list reached overrides.items() and failed as a 500.
            raise ValueError(
                "REPLAY_CONFIGURATION_INVALID: overrides must map each factor to a level"
            )
        if overrides and mode != ReplayMode.BRANCH:
            raise ValueError(
                "REPLAY_CONFIGURATION_INVALID: overrides are only accepted for "
                f"branch replay, not {mode.value}"
            )
        if boundary is not None and not isinstance(boundary, str):
            raise ValueError("REPLAY_BOUNDARY: boundary must be a string")
        if mode == ReplayMode.PARTIAL and not boundary:
            raise ValueError("REPLAY_CONFIGURATION_INVALID: partial replay requires a boundary")
        if mode == ReplayMode.BRANCH:
            if not boundary:
                raise ValueError("REPLAY_CONFIGURATION_INVALID: branch replay requires a boundary")
            if not justification:
                raise ValueError(
                    "REPLAY_CONFIGURATION_INVALID: branch replay requires a justification"
                )
        if mode == ReplayMode.FULL and (artifact_ids or boundary):
            raise ValueError(
                "REPLAY_CONFIGURATION_INVALID: full replay does not accept "
                "artifact_ids or a boundary"
            )
        if artifact_ids and mode != ReplayMode.ARTIFACT:
            raise ValueError(
                "REPLAY_CONFIGURATION_INVALID: artifact_ids are only accepted for artifact "
                f"replay, not {mode.value}"
            )

    @staticmethod
    def _normalize_boundary(
        mode: ReplayMode,
        boundary: str | None,
        process_ids: set[str],
        dependency_map: Mapping[str, list[str]] | None = None,
    ) -> tuple[str | None, int | None, str | None, set[str]]:
        """Parse a boundary into a normalized description and its parts.

        First release accepts only ``phase:N`` and ``event:ID`` boundaries
        plus a dependency-closed comma-separated process selection; any other
        form fails as unsupported. A negative phase boundary or a
        selection with an unsatisfied dependency is rejected rather than
        silently treated as a valid checkpoint.
        """
        phase_boundary: int | None = None
        event_boundary: str | None = None
        frozen_processes: set[str] = set()
        if mode in {ReplayMode.PARTIAL, ReplayMode.BRANCH} and boundary:
            if boundary.startswith("phase:"):
                try:
                    phase_boundary = int(boundary.split(":", 1)[1])
                except ValueError as exc:
                    raise ValueError("REPLAY_BOUNDARY: phase boundary must be an integer") from exc
                if phase_boundary < 0:
                    raise ValueError(
                        "REPLAY_BOUNDARY_UNSUPPORTED: phase boundary must be non-negative"
                    )
            elif boundary.startswith("event:"):
                event_boundary = boundary.split(":", 1)[1]
            else:
                names = {name.strip() for name in boundary.split(",") if name.strip()}
                unknown = names - process_ids
                if unknown:
                    raise ValueError(
                        "REPLAY_BOUNDARY_UNSUPPORTED: unknown process selection: "
                        + ", ".join(sorted(unknown))
                    )
                # A process selection is only a valid prefix boundary when
                # it is dependency-closed — every dependency of a frozen
                # process must also be frozen.
                for process_id, deps in (dependency_map or {}).items():
                    if process_id not in names:
                        continue
                    missing_deps = [dep for dep in deps if dep not in names]
                    if missing_deps:
                        raise ValueError(
                            "REPLAY_BOUNDARY_UNSUPPORTED: process selection '"
                            + process_id
                            + "' freezes a process whose dependencies are not frozen: "
                            + ", ".join(sorted(missing_deps))
                        )
                frozen_processes = names
        else:
            frozen_processes = set()
        return boundary, phase_boundary, event_boundary, frozen_processes

    @staticmethod
    def derive_manifest_seeds(
        randomness: Mapping[str, Any],
        random_streams: Any,
        matching: Mapping[str, Any] | None = None,
    ) -> dict[str, int]:
        """Derive every named stream seed from a manifest's own recorded inputs.

        One derivation shared by manifest construction and by import
        verification, so a manifest's ``seeds`` can always be checked against
        the identity it claims.
        """
        matching = matching if isinstance(matching, Mapping) else {}
        shared_streams = matching.get("shared_streams", [])
        matched = matching.get("enabled") is True and isinstance(shared_streams, list)
        identity = str(randomness["run_id"])
        experiment_id = str(randomness.get("experiment_id", ""))
        condition_id = str(randomness.get("condition_id", "base"))
        replication = int(randomness.get("replication", 1))
        seeds: dict[str, int] = {
            "conventional": derive_seed(
                0,
                identity,
                "run-manifest",
                experiment_id=experiment_id,
                condition_id=condition_id,
                replication=replication,
                matching_key=(
                    "conventional" if matched and "conventional" in shared_streams else None
                ),
            )
        }
        for stream in random_streams or []:
            if isinstance(stream, Mapping) and stream.get("id"):
                stream_id = str(stream["id"])
                seeds[stream_id] = derive_seed(
                    int(stream.get("seed", 0)),
                    identity,
                    stream_id,
                    experiment_id=experiment_id,
                    condition_id=condition_id,
                    replication=replication,
                    matching_key=(stream_id if matched and stream_id in shared_streams else None),
                )
        return seeds

    @classmethod
    def verify_manifest_seeds(cls, manifest: Mapping[str, Any]) -> None:
        """Reject a manifest whose seeds cannot be derived from its own identity.

        A manifest is the record of the configuration a realization arose from.
        If its ``seeds`` do not follow from the identity it states, it cannot
        reconstruct the run it names — the case a rekeyed or hand-edited copy
        produces. Manifests predating ``randomness_inputs`` carry no recorded
        identity and are left to the legacy path.
        """
        randomness = manifest.get("randomness_inputs")
        recorded = manifest.get("seeds")
        if not isinstance(randomness, Mapping) or not isinstance(recorded, Mapping):
            return
        streams = manifest.get("random_streams")
        if isinstance(manifest.get("matching"), Mapping):
            candidates = [cls.derive_manifest_seeds(randomness, streams, manifest["matching"])]
        else:
            # A manifest written before the matching block was retained cannot
            # say whether its streams were matched, and matched streams derive
            # differently. Accept either reading rather than rejecting evidence
            # this check simply cannot reconstruct.
            every_stream = [
                str(stream["id"])
                for stream in streams or []
                if isinstance(stream, Mapping) and stream.get("id")
            ]
            candidates = [
                cls.derive_manifest_seeds(randomness, streams, None),
                cls.derive_manifest_seeds(
                    randomness,
                    streams,
                    {"enabled": True, "shared_streams": [*every_stream, "conventional"]},
                ),
            ]
        for expected in candidates:
            mismatched = sorted(
                stream
                for stream, value in recorded.items()
                if stream in expected and int(value) != int(expected[stream])
            )
            if not mismatched:
                return
        raise ValueError(
            "MANIFEST_SEED_MISMATCH: seeds "
            f"{mismatched} do not derive from the recorded identity "
            f"'{randomness.get('run_id')}'; the manifest cannot reconstruct "
            "the run it names"
        )

    def _resolve_seed_scheme(self, run: Mapping[str, Any]) -> str:
        """The seed scheme a run's draws use, from its manifest or its lineage.

        A run's own frozen manifest wins: its ``seed_scheme`` when one was
        recorded, or, for a manifest written before schemes were recorded, the
        side of ``SEED_SCHEME_CUTOFF`` its ``generated_at`` falls on.
        A run that has no manifest yet has drawn nothing: a replay child takes
        the scheme resolved for its ``replay_of`` parent, walking further while
        a parent has no manifest, and a root starts on the current scheme.

        A recorded value that is not one of the named schemes, and a manifest
        that records neither a scheme nor a readable ``generated_at``, are
        refused rather than guessed: choosing for them would change seeds the
        run may already have drawn.
        """
        current = run
        seen: set[str] = set()
        while True:
            manifest = current.get("manifest")
            if isinstance(manifest, Mapping):
                if "seed_scheme" in manifest:
                    scheme = manifest["seed_scheme"]
                    if not isinstance(scheme, str) or scheme not in SEED_SCHEMES:
                        raise ValueError(
                            f"RUN_SEED_SCHEME: run '{current.get('id')}' records unknown seed "
                            f"scheme {scheme!r}; expected one of {sorted(SEED_SCHEMES)}"
                        )
                    return scheme
                generated_at = manifest.get("generated_at")
                if generated_at is None:
                    raise ValueError(
                        f"RUN_SEED_SCHEME: run '{current.get('id')}' has no seed_scheme and "
                        "no generated_at to read one from"
                    )
                try:
                    parsed = datetime.fromisoformat(str(generated_at))
                except (TypeError, ValueError) as exc:
                    raise ValueError(
                        f"RUN_SEED_SCHEME: run '{current.get('id')}' has no seed_scheme and "
                        f"its generated_at {generated_at!r} is not a readable time"
                    ) from exc
                if parsed.tzinfo is None:
                    parsed = parsed.replace(tzinfo=UTC)
                if parsed.astimezone(UTC) < SEED_SCHEME_CUTOFF:
                    return SEED_SCHEME_PER_ACTOR
                return SEED_SCHEME_PER_ROUND_ATTEMPT
            parent = current.get("replay_of")
            if not parent:
                return SEED_SCHEME_PER_ROUND_ATTEMPT
            if str(parent) in seen:
                raise ValueError("REPLAY_LINEAGE_INVALID: cyclic seed-scheme lineage")
            seen.add(str(parent))
            current = self.get_run(str(parent))

    def _randomness_inputs(self, run: Mapping[str, Any]) -> dict[str, Any]:
        """Resolve and freeze seed inputs independently of mutable local lineage.

        New bundles carry these inputs, so a foreign root need not exist in
        the receiving workspace. Legacy local children can still resolve them
        through their parent; imported legacy roots use their retained manifest.
        """
        current = run
        seen: set[str] = set()
        while True:
            manifest = current.get("manifest") or {}
            frozen = manifest.get("randomness_inputs")
            if isinstance(frozen, Mapping):
                return {
                    "run_id": str(frozen["run_id"]),
                    "experiment_id": str(frozen["experiment_id"]),
                    "condition_id": str(frozen["condition_id"]),
                    "replication": int(frozen["replication"]),
                }
            parent = current.get("replay_of")
            if not parent:
                return {
                    "run_id": self._root_source_run_id(current),
                    "experiment_id": str(
                        current.get("experiment_id")
                        or manifest.get("experiment_id")
                        or (manifest.get("execution") or {}).get("origin_experiment_id")
                        or ""
                    ),
                    "condition_id": str(
                        current.get("condition_id", manifest.get("condition_id", "base"))
                    ),
                    "replication": int(current.get("replication", manifest.get("replication", 1))),
                }
            if str(parent) in seen:
                raise ValueError("REPLAY_LINEAGE_INVALID: cyclic randomness lineage")
            seen.add(str(parent))
            current = self.get_run(str(parent))

    def _root_source_run_id(self, run: Mapping[str, Any]) -> str:
        """The original source run id for a replay lineage.

        Randomness must derive from the root source identity, never from an
        intermediate replay child, a derived branch identity, or the LOCAL id
        used when a run was imported. Imported runs preserve the original
        source id in ``manifest.origin.source_run_id``; when that id does not
        exist in this workspace (a foreign import), the preserved id itself is
        the randomness identity.
        """
        source_id = str(run.get("replay_of") or "")
        if not source_id:
            source_id = str(
                ((run.get("manifest") or {}).get("origin") or {}).get("source_run_id") or ""
            )
        if not source_id:
            return str(run.get("id", ""))
        seen: set[str] = set()
        current = source_id
        while current and current not in seen:
            seen.add(current)
            try:
                source = self.get_run(current)
            except KeyError:
                # A preserved foreign source id: no local record to walk; it is
                # the root identity.
                return current
            next_hop = str(source.get("replay_of") or "")
            if not next_hop:
                # An imported intermediate: continue through its preserved
                # original id (which may itself be foreign or a local root).
                next_hop = str(
                    ((source.get("manifest") or {}).get("origin") or {}).get("source_run_id") or ""
                )
            if not next_hop or next_hop == current:
                return current
            current = next_hop
        return current

    def _generative_process_ids(self, build_ref: str | Path) -> set[str]:
        """Process ids that invoke an LLM: generative AND semantic-evaluator.

        Recorded-output retrieval and full-replay substitution must cover
        every LLM-invoking executor, not only ``mode == generative``.
        Build refs may be workspace-relative (e.g. restored imports), so
        resolve against this workspace before reading the build files.
        """
        build_path = self.resolve_path(
            Path(build_ref) if isinstance(build_ref, Path) else str(build_ref)
        )
        processes = json.loads((build_path / "processes.json").read_text())
        return {
            str(process["id"])
            for process in processes
            if process.get("executor", {}).get("mode") in {"generative", "semantic-evaluator"}
        }

    def _reconstruct_imported_build(
        self, source_path: Path, bundle_manifest: Mapping[str, Any] | None, target_id: str
    ) -> tuple[str, bool]:
        """Restore a verified executable build from a reproducibility bundle.

        When the bundle carries the executable build files, reconstruct
        them under ``builds/``, write a fresh integrity manifest, register the
        build so replay/reexecution work, and return (build_ref, restored).
        When no executable files are present, import stays exploration-only.
        """
        executable_files = (
            "processes.json",
            "process_graph.json",
            "context_policies.json",
            "state_model.json",
            "artifact_catalog.json",
            "outcome_plan.json",
            "protocol.json",
            "build_manifest.json",
            "validation_report.json",
        )
        if not all((source_path / name).is_file() for name in executable_files):
            return "", False
        build_manifest = json.loads((source_path / "build_manifest.json").read_text())
        build_hash = str(build_manifest.get("build_hash", ""))
        if not build_hash:
            raise ValueError(
                "IMPORT_BUILD: reproducibility bundle has no build_hash in build_manifest.json"
            )
        # The id comes from the caller or from the bundle's own manifest, and it
        # was interpolated into a path unchecked: "../../pwned" wrote a complete
        # executable build directory outside the workspace, reachable through
        # POST /runs/import. resolve_path refuses what escapes; the separator
        # check refuses a name that would nest the build somewhere unexpected
        # inside it.
        safe_id = _safe_path_name(target_id, "run id")
        stem = f"builds/{safe_id}-imported-{build_hash[:8]}"
        build_dir = self.resolve_path(stem)
        # The run does not exist yet, so a directory already at this name is not
        # this import's: an earlier refused import, or a run since removed. It is
        # neither written into nor deleted -- the bundle's files were copied over
        # whatever was there before the later checks could refuse the bundle. The
        # import takes the next free name instead.
        attempt = 2
        while build_dir.exists():
            build_dir = self.resolve_path(f"{stem}-{attempt}")
            attempt += 1
        build_dir.mkdir(parents=True)
        # Cleared when the import commits. A later refusal rolls the registry
        # row back; without this the directory stayed and GET /builds listed it.
        self._import_build_dir = build_dir
        for name in executable_files:
            target = build_dir / name
            target.write_bytes((source_path / name).read_bytes())
        for name in (
            "model_profiles.json",
            "prompt_templates.json",
            "initialization.json",
            "data_manifest.json",
            "schemas.json",
            "package_closure.json",
            "theory_execution_plan.json",
            # An accepted reading is evidence about this build, so it has to
            # survive the round trip that carries it: the bundle gained it and
            # the import dropped it, which loses it just as completely.
            "readback.json",
        ):
            if (source_path / name).is_file():
                (build_dir / name).write_bytes((source_path / name).read_bytes())
        # Restore the verified carried outside copies and their record. They are
        # written before the closure so a refusal after they exist still leaves
        # the build cleanup to remove them; nothing reads them yet.
        _restore_bundle_outside_code(source_path, build_dir, bundle_manifest)
        # Restore the run-pinned package closure bytes from the bundle's
        # ``package/`` tree into ``closure/`` so the reconstructed build can be
        # re-exported in reproducibility mode (package_closure.json lists the
        # package-relative asset paths used by _write_bundle).
        closure_manifest_path = build_dir / "package_closure.json"
        if closure_manifest_path.is_file():
            try:
                closure_manifest = json.loads(closure_manifest_path.read_text())
                assets = closure_manifest.get("assets") or []
            except json.JSONDecodeError:
                assets = []
            for asset in assets:
                if not isinstance(asset, Mapping):
                    continue
                relative = str(asset.get("path", ""))
                if not _is_contained_relative(relative):
                    raise ValueError(f"IMPORT_BUILD: unsafe closure asset path '{relative}'")
                source_asset = source_path / "package" / relative
                if not source_asset.is_file() or has_symlink(
                    source_path / "package", Path(relative)
                ):
                    raise ValueError(f"IMPORT_BUILD: closure asset missing in bundle: {relative}")
                target = build_dir / "closure" / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(source_asset.read_bytes())
                # Empirical data assets must also land in the build's
                # ``data/`` directory — the runtime reads them there when
                # initialization.mode is "empirical" (data_source is
                # relative to the build root, e.g. data/population.csv), and
                # the closure tree alone is not consulted at dispatch time.
                if relative.startswith("data/"):
                    data_target = build_dir / relative
                    data_target.parent.mkdir(parents=True, exist_ok=True)
                    data_target.write_bytes(source_asset.read_bytes())
        # Regenerate the integrity manifest for the reconstructed build and
        # verify it (mirrors the compiler's per-file digest table). The
        # outside_code.json record is listed, so deleting or editing it is
        # refused as BUILD_INTEGRITY. The copies under outside_code/ are not:
        # the part that loads them authenticates each against the run's frozen
        # source_sha256, so a changed copy is refused on identity, not integrity.
        integrity: dict[str, str] = {}
        for path in sorted(build_dir.rglob("*")):
            relative = path.relative_to(build_dir).as_posix()
            # A reading of the build is advisory evidence about it, not part of
            # it: the compiler writes the manifest before any reading exists, so
            # hashing one here would both diverge from the original build and
            # make a second reading invalidate the build it describes.
            if (
                path.is_file()
                and relative != "readback.json"
                and not relative.startswith("outside_code/")
            ):
                integrity[relative] = hashlib.sha256(path.read_bytes()).hexdigest()
        if "build_manifest.json" in integrity:
            integrity["manifest_hash"] = integrity["build_manifest.json"]
        (build_dir / "integrity_manifest.json").write_text(
            json.dumps(integrity, sort_keys=True, indent=2) + "\n"
        )
        StudyCompiler.verify_build(build_dir)
        self.persistence.record_study_build(
            {
                "build_hash": build_hash,
                "study_id": str(build_manifest.get("study_id", "")),
                "package_version": 0,
                "package_content_hash": "",
                "compiler_version": str(build_manifest.get("compiler_version", "1.0")),
                "created_at": datetime.now(UTC).isoformat(),
                "path": str(build_dir),
            }
        )
        return str(build_dir.relative_to(self.workspace)), True

    def _replay_child_payload(
        self,
        *,
        source: Mapping[str, Any],
        source_run_id: str,
        build_ref: str,
        child_run_id: str,
        mode: ReplayMode,
        boundary: str | None,
        justification: str | None,
        overrides: Mapping[str, Any] | None,
        effective_factors: Mapping[str, Any],
        effective_condition: Mapping[str, Any],
        replication: int,
        marked_process_ids: list[str],
    ) -> dict[str, Any]:
        """The run payload ``replay_run`` and the conformance check both create.

        Building it once keeps every inherited field -- the condition, the
        applied factors, the world, the cap and the unsupplied marked processes
        -- the same in both children, so a check child is an ordinary full
        replay child apart from its id and its in-memory watch.
        """
        return {
            "id": child_run_id,
            "study_id": source.get("study_id"),
            "build": build_ref,
            "replay_of": source_run_id,
            "replay_mode": mode.value,
            "replay_boundary": boundary,
            "replay_justification": justification,
            "replay_overrides": {
                "requested": dict(overrides or {}),
                "applied": dict(effective_factors),
            },
            # Effective-configuration inheritance (RPL-001): the branch keeps
            # the source condition/factors/replication unless a branchable
            # factor override produced a derived condition.
            "condition_id": effective_condition["id"],
            "condition": dict(effective_condition),
            "replication": replication,
            **({"replay_unsupplied_processes": marked_process_ids} if marked_process_ids else {}),
            # The world and the cap are part of what was realised, so a
            # branch that drops them re-runs a different configuration
            # while claiming to reproduce this one: a replay of a
            # world-b run was seeded from the package's world-a, and a
            # replay of a capped run ran uncapped and read complete.
            **(
                {"initialization": dict(source["initialization"])}
                if isinstance(source.get("initialization"), Mapping)
                else {}
            ),
            **(
                {"max_events": int(source["max_events"])}
                if isinstance(source.get("max_events"), int)
                else {}
            ),
        }

    def replay_run(
        self,
        run_id: str,
        *,
        mode: ReplayMode = ReplayMode.FULL,
        artifact_ids: tuple[str, ...] = (),
        boundary: str | None = None,
        overrides: dict[str, Any] | None = None,
        justification: str | None = None,
        preview_token: str | None = None,
    ) -> dict[str, Any]:
        """Execute a replay (REP-003) under the semantics of its mode and boundary.

        FULL reuses the recorded invocations for the complete trajectory and
        fails if any required record is unavailable; it rejects overrides.
        ARTIFACT retrieves the selected retained artifacts only: no child run
        is created and no provider is invoked, so it is never described as a
        new simulation. PARTIAL/BRANCH freeze the recorded prefix at
        ``boundary`` and re-execute the suffix; BRANCH additionally requires a
        justification and a digest-bound preview confirmation. PARTIAL and
        BRANCH inherit the source condition, factors and replication, and only
        declared branchable protocol factors may change in BRANCH (RPL-001..004).
        """
        source = self.get_run(run_id)
        if mode == ReplayMode.FULL and overrides:
            raise ValueError(
                "REPLAY_CONFIGURATION_INVALID: full replay reuses the recorded "
                "trajectory and does not accept overrides"
            )
        build_ref = source.get("build") or source.get("build_path")
        if not build_ref:
            raise ValueError("REPLAY_SOURCE_MISSING: source run has no compiled build")
        if mode == ReplayMode.ARTIFACT:
            # Artifact replay is retrieval of retained artifacts,
            # not a new simulation. No child run, no provider, no preview, and
            # no intervention configuration (overrides/justification are
            # rejected on the execution path just as the preview does).
            if overrides:
                raise ValueError(
                    "REPLAY_CONFIGURATION_INVALID: overrides are only accepted for "
                    "branch replay, not artifact"
                )
            if justification or boundary:
                raise ValueError(
                    "REPLAY_CONFIGURATION_INVALID: artifact replay is retrieval-only "
                    "and does not accept a boundary or justification"
                )
            retained = []
            if artifact_ids:
                retained = [
                    artifact
                    for artifact in self.artifacts_for_run(run_id)
                    if artifact.get("artifact_id") in artifact_ids
                ]
                # Retrieval of named artifacts: one that is not there is an
                # error, not a smaller answer. Dropping it reported success for a
                # request that retrieved nothing it asked for.
                found = {str(artifact.get("artifact_id")) for artifact in retained}
                missing = sorted(set(artifact_ids) - found)
                if missing:
                    raise NotFoundError(
                        f"run '{run_id}' has no artifact {', '.join(map(repr, missing))}"
                    )
            else:
                recorded = self._recorded_process_outputs(run_id, ())
                generative_ids = self._generative_process_ids(build_ref)
                retained_processes = sorted(set(recorded) & generative_ids)
                if not retained_processes:
                    raise ValueError(
                        "REPLAY_EVIDENCE_INCOMPLETE: artifact replay has no retained "
                        "generative outputs to retrieve"
                    )
                retained = [
                    artifact
                    for artifact in self.artifacts_for_run(run_id)
                    if isinstance(artifact.get("payload"), dict)
                    and artifact["payload"].get("process_id") in retained_processes
                ]
            return {
                "run_id": run_id,
                "source_run_id": run_id,
                "mode": mode.value,
                "artifacts": retained,
                "overrides": {},
                "lineage": {
                    "source_run_id": run_id,
                    "mode": mode.value,
                    "retrieval": True,
                },
            }
        self._validate_replay_request(mode, artifact_ids, boundary, justification, overrides)
        build_path = self.resolve_path(build_ref)
        StudyCompiler.verify_build(build_path)
        processes = json.loads((build_path / "processes.json").read_text())
        # A replay is not refused for a marked process it cannot supply (d110),
        # but the child says which processes it could not reproduce: their
        # executor is the build's own, which produces nothing.
        marked_process_ids = _marked_process_ids(processes)
        # Every non-artifact replay re-executes study code live. Doing so under
        # code other than the source run's would present a different model as a
        # replay of the recorded one.
        source_manifest = source.get("manifest")
        frozen_code = (
            source_manifest.get("executor_code") if isinstance(source_manifest, Mapping) else None
        )
        if isinstance(frozen_code, Mapping) and frozen_code:
            changed_code = _changed_executor_code(
                frozen_code, _executor_code_identity(processes, build_path)
            )
            if changed_code:
                raise ValueError(
                    "REPLAY_CODE_CHANGED: the study code for "
                    f"{', '.join(changed_code)} differs from the code source run "
                    f"'{run_id}' ran; restore it to replay that run"
                )
        changed_extensions = _changed_used_extensions(
            source_manifest, _used_extension_ids(build_path), self._extensions
        )
        if changed_extensions:
            details = ", ".join(
                f"{extension_id} {reason}" for extension_id, reason in changed_extensions.items()
            )
            raise ValueError(
                "REPLAY_CODE_CHANGED: the used extensions differ from the record "
                f"source run '{run_id}' froze ({details}); restore them to replay "
                "that run"
            )
        process_ids = {str(process["id"]) for process in processes}
        dependency_map = {
            str(process["id"]): list(process.get("dependencies", {}).get("after", []))
            for process in processes
        }
        normalized_boundary, phase_boundary, event_boundary, frozen_processes = (
            self._normalize_boundary(mode, boundary, process_ids, dependency_map)
        )
        # A phase boundary beyond the source's executed phases must fail
        # even on the execution path (preview and execution agree). The
        # terminal state (one past the last executed phase) is the final
        # valid boundary; anything further has no retained evidence.
        if phase_boundary is not None and mode in {ReplayMode.PARTIAL, ReplayMode.BRANCH}:
            executed_phases = {int(e.get("phase", 0)) for e in self.trace_run(run_id)}
            if not executed_phases:
                raise ValueError(
                    "REPLAY_BOUNDARY_UNSUPPORTED: source run has no executed "
                    f"phases; there is no checkpoint evidence for phase boundary {phase_boundary}"
                )
            if phase_boundary > (max(executed_phases) + 1):
                raise ValueError(
                    "REPLAY_BOUNDARY_UNSUPPORTED: phase boundary "
                    f"{phase_boundary} is beyond the source run's executed phases "
                    f"(max {max(executed_phases)})"
                )
        source_condition = {
            "id": str(source.get("condition_id", "base")),
            "factors": dict((source.get("condition") or {}).get("factors", {})),
        }
        protocol = json.loads((build_path / "protocol.json").read_text())
        effective_factors = self._branch_factors(protocol, source_condition, overrides or {})
        effective_condition = dict(source_condition)
        if mode == ReplayMode.BRANCH:
            source_factor_map = dict(source_condition.get("factors") or {})
            diff = {
                key: value
                for key, value in effective_factors.items()
                if source_factor_map.get(key) != value
            }
            if not diff:
                raise ValueError(
                    "REPLAY_NO_EFFECTIVE_CHANGE: branch overrides produce no effective "
                    "factor change; use partial replay instead"
                )
            effective_condition = {
                "id": f"derived-{source_condition['id']}-branch",
                "factors": dict(effective_factors),
            }
            if not preview_token:
                raise ValueError(
                    "REPLAY_PREVIEW_STALE: branch replay requires a confirmed preview "
                    "token from replay_preview"
                )
        if mode in {ReplayMode.PARTIAL, ReplayMode.BRANCH} and not preview_token:
            raise ValueError(
                "REPLAY_PREVIEW_STALE: partial/branch replay requires the confirmed "
                "preview token from replay_preview"
            )
        if preview_token is not None:
            expected = self.replay_preview(
                run_id,
                mode=mode,
                artifact_ids=artifact_ids,
                boundary=normalized_boundary,
                overrides=overrides,
                justification=justification,
            )["preview_token"]
            if preview_token != expected:
                raise ValueError(
                    "REPLAY_PREVIEW_STALE: preview token does not match the requested "
                    "configuration; re-run replay_preview and confirm"
                )
        inherited_replication = int(source.get("replication", 1))
        # RPL-T06: the child id is derived from the confirmed configuration, so a
        # duplicate confirmed submission returns the same child instead of a
        # fresh realization (idempotent retries).
        import hashlib as _replay_hash
        import json as _replay_json

        child_key = _replay_hash.sha256(
            _replay_json.dumps(
                {
                    "source_run_id": run_id,
                    "mode": mode.value,
                    "boundary": boundary,
                    "overrides": dict(overrides or {}),
                    "justification": justification or "",
                    "effective_condition": dict(effective_condition),
                    "replication": inherited_replication,
                },
                sort_keys=True,
                separators=(",", ":"),
            ).encode()
        ).hexdigest()[:12]
        replay_run_id = f"{run_id}-replay-{child_key}"
        # A failed child stays listed as evidence and cannot be executed again, so
        # a repeat of the same request runs under the next free id.
        retry = 1
        while True:
            try:
                failed = self.get_run(replay_run_id).get("status") == "failed"
            except NotFoundError:
                break
            if not failed:
                break
            retry += 1
            replay_run_id = f"{run_id}-replay-{child_key}-retry{retry}"
        # One builder for both the first execution and every later one: the
        # recorded executors and the attempt allowance are read from the
        # source's committed rows, so an interrupted child resumed later is
        # given what replay_run gave it (Issue #203).
        executor_overrides, attempt_grants = self._replay_executor_plan(
            run_id, mode, boundary, replay_run_id
        )
        try:
            self.create_run(
                self._replay_child_payload(
                    source=source,
                    source_run_id=run_id,
                    build_ref=build_ref,
                    child_run_id=replay_run_id,
                    mode=mode,
                    boundary=boundary,
                    justification=justification,
                    overrides=overrides,
                    effective_factors=effective_factors,
                    effective_condition=effective_condition,
                    replication=inherited_replication,
                    marked_process_ids=marked_process_ids,
                )
            )
        except Exception as exc:
            if "ALREADY_EXISTS" in str(exc):
                # Duplicate confirmed request: return the existing child run.
                existing = self.get_run(replay_run_id)
                # A child refused before it started never ran; the retry runs it.
                if (
                    existing.get("status") == "created"
                    and not self.persistence.event_marker(replay_run_id)[0]
                ):
                    self.execute_run(
                        replay_run_id,
                        executor_overrides=executor_overrides,
                        _attempt_grants=attempt_grants or None,
                    )
                    # The child just ran: its record, and so its result, is new.
                    existing = self.get_run(replay_run_id)
                return {
                    "run_id": replay_run_id,
                    "source_run_id": run_id,
                    "mode": mode.value,
                    "artifacts": self.artifacts_for_run(replay_run_id),
                    "overrides": dict(overrides or {}),
                    "lineage": {
                        "source_run_id": run_id,
                        "mode": mode.value,
                        "boundary": boundary,
                        "justification": justification,
                        "effective_condition": dict(existing.get("condition", {})),
                        "replication": int(existing.get("replication", 1)),
                        **(
                            {"replay_unsupplied_processes": existing["replay_unsupplied_processes"]}
                            if "replay_unsupplied_processes" in existing
                            else {}
                        ),
                        # A repeated full request returns the stored result and
                        # does not compare again (Issue #333, criterion 11).
                        **(
                            {"replay_result": existing["replay_result"]}
                            if "replay_result" in existing
                            else {}
                        ),
                    },
                }
            raise
        self.execute_run(
            replay_run_id,
            executor_overrides=executor_overrides,
            _attempt_grants=attempt_grants or None,
        )
        child = self.get_run(replay_run_id)
        return {
            "run_id": replay_run_id,
            "source_run_id": run_id,
            "mode": mode.value,
            "artifacts": self.artifacts_for_run(replay_run_id),
            "overrides": dict(overrides or {}),
            "lineage": {
                "source_run_id": run_id,
                "mode": mode.value,
                "boundary": boundary,
                "justification": justification,
                "effective_condition": dict(effective_condition),
                "replication": inherited_replication,
                **(
                    {"replay_unsupplied_processes": marked_process_ids}
                    if marked_process_ids
                    else {}
                ),
                # The child's record and the returned lineage carry the same
                # result (Issue #333, criterion 1).
                **({"replay_result": child["replay_result"]} if "replay_result" in child else {}),
            },
        }

    def check_conformance(self, run_id: str) -> dict[str, Any]:
        """Compare a completed run with its own full replay's declared calls.

        The check's own full replay child is made first. Only once that child has
        settled -- ``completed`` or ``failed`` -- does every captured call of a
        declaration-bound function get made again, in captured order, with the
        same invocation and executor. Each pair is compared on its canonical
        form and the ordered status table decides the report, which is plain
        JSON-serialisable data.

        The source refusals ``_conformance_replay`` raises propagate before any
        child is made. A child that did not settle is not an error: no captured
        call is made again and the table reports it ``incomplete``.
        """
        replay = self._conformance_replay(run_id)
        child = replay["child"]
        source = self.get_run(str(replay["source_run_id"]))
        build_ref = source.get("build") or source.get("build_path")
        build_path = self.resolve_path(str(build_ref)) if build_ref else None
        processes = json.loads((build_path / "processes.json").read_text()) if build_path else []
        declared = _declared_package_writes(processes, build_path)

        functions: dict[str, dict[str, Any]] = {}
        for process in processes:
            if not isinstance(process, Mapping):
                continue
            process_id = str(process.get("id"))
            if process_id not in declared:
                continue
            reference = executor_code_reference(process) or ""
            package = _package_reference_parts(reference)
            declaration_id = ""
            if package is not None:
                _, entry = _package_declaration_entry(build_path, *package)
                if isinstance(entry, Mapping):
                    declaration_id = str(entry.get("id", ""))
            functions[process_id] = {
                "process_id": process_id,
                "declaration_id": declaration_id,
                "reference": reference,
                "calls": 0,
                "agreed": 0,
                "disagreed": 0,
                "disagreements": [],
            }

        # Second calls happen only after the child settled: an unsettled child
        # may still own its execution elsewhere, and the report has no way to
        # say that a captured call was left uncompared without breaking
        # ``agreed + disagreed == calls``. The table still reports it incomplete.
        settled = str(child.get("status")) in {"completed", "failed"}
        for call in replay["calls"] if settled else ():
            function = functions.get(str(call["process_id"]))
            if function is None:
                continue
            function["calls"] += 1
            error = call.get("error")
            first = _conformance_canonical(error if error is not None else call["result"])
            try:
                again = call["executor"].execute(call["invocation"])
            except Exception as exc:  # noqa: BLE001 - a raised second call is compared
                second = _conformance_canonical(exc)
            else:
                second = _conformance_canonical(again)
            fields = _conformance_differing_fields(first, second)
            if not fields:
                function["agreed"] += 1
                continue
            function["disagreed"] += 1
            function["disagreements"].append(
                {
                    "invocation_id": str(call["invocation_id"]),
                    "phase": call["phase"],
                    "actor_ids": list(call["actor_ids"]),
                    "fields": fields,
                    "first": first,
                    "second": second,
                }
            )

        ordered = [functions[process_id] for process_id in sorted(functions)]
        labels = _process_code_labels(processes, build_path)
        not_checked: list[dict[str, str]] = []
        for process_id in sorted(labels):
            if process_id in declared:
                continue
            label = labels[process_id]
            if label.get("supplied_by_caller"):
                not_checked_reason = "supplied_at_run_time"
            elif label.get("opaque") == "unknown":
                not_checked_reason = "declarations_unreadable"
            elif label.get("outside_code"):
                not_checked_reason = "outside_code"
            else:
                not_checked_reason = "undeclared_package_code"
            not_checked.append({"process_id": process_id, "reason": not_checked_reason})

        status, reason = _conformance_status(child, ordered)
        return {
            "run_id": str(replay["source_run_id"]),
            "child_run_id": str(replay["child_run_id"]),
            "child_status": str(child.get("status")),
            "replay_result": child.get("replay_result"),
            "status": status,
            "reason": reason,
            "compared_fields": list(_CONFORMANCE_COMPARED_FIELDS),
            "not_compared": list(_CONFORMANCE_NOT_COMPARED_FIELDS),
            "functions": ordered,
            "not_checked": not_checked,
        }

    def _conformance_replay(self, run_id: str) -> dict[str, Any]:
        """Run a fresh full replay child of a completed run, watching declared calls.

        The child is an ordinary full replay child apart from its id and the
        in-memory watch: it is created from the same source, executed with the
        same recorded generative executors and attempt grants, and settled with
        the same comparison. Each declaration-bound package executor is wrapped
        only here, and the wrapper records the invocation before calling it,
        then the result or the raised exception, before re-raising. The source
        is never written and no provider is called.

        Returns the source and child ids, the child's record as ``get_run``
        reads it (still ``created`` when its execution was refused before it
        ran), and the captured calls in execution order.
        """
        source = self.get_run(run_id)
        if str(source.get("status")) != "completed":
            raise ValueError(
                f"CONFORMANCE_SOURCE_NOT_COMPLETED: run '{run_id}' is "
                f"{source.get('status')!r}; a conformance check needs a completed run"
            )
        build_ref = source.get("build") or source.get("build_path")
        if not build_ref:
            raise ValueError(
                f"CONFORMANCE_SOURCE_MISSING: run '{run_id}' has no compiled build; "
                "a conformance check needs a compiled build"
            )
        try:
            build_path = self.resolve_path(build_ref)
            StudyCompiler.verify_build(build_path)
        except Exception as exc:
            raise ValueError(
                f"CONFORMANCE_SOURCE_MISSING: run '{run_id}' names build "
                f"'{build_ref}', which is not a compiled build a conformance check "
                f"can replay: {exc}"
            ) from exc
        processes = json.loads((build_path / "processes.json").read_text())
        protocol = json.loads((build_path / "protocol.json").read_text())
        source_manifest = source.get("manifest")
        frozen_code = (
            source_manifest.get("executor_code") if isinstance(source_manifest, Mapping) else None
        )
        if isinstance(frozen_code, Mapping) and frozen_code:
            changed_code = _changed_executor_code(
                frozen_code, _executor_code_identity(processes, build_path)
            )
            if changed_code:
                raise ValueError(
                    "REPLAY_CODE_CHANGED: the study code for "
                    f"{', '.join(changed_code)} differs from the code source run "
                    f"'{run_id}' ran; restore it to replay that run"
                )
        changed_extensions = _changed_used_extensions(
            source_manifest, _used_extension_ids(build_path), self._extensions
        )
        if changed_extensions:
            details = ", ".join(
                f"{extension_id} {reason}" for extension_id, reason in changed_extensions.items()
            )
            raise ValueError(
                "REPLAY_CODE_CHANGED: the used extensions differ from the record "
                f"source run '{run_id}' froze ({details}); restore them to replay "
                "that run"
            )
        # A new child every time: a repeated ordinary replay returns its stored
        # matched child (#333), which would have made no call to watch.
        child_run_id = ""
        while not child_run_id:
            candidate = f"{run_id}-conformance-{uuid.uuid4().hex[:12]}"
            try:
                self.get_run(candidate)
            except NotFoundError:
                child_run_id = candidate
        executor_overrides, attempt_grants = self._replay_executor_plan(
            run_id, ReplayMode.FULL, None, child_run_id
        )
        calls: list[dict[str, Any]] = []
        declared = _declared_package_writes(processes, build_path)
        watched = [
            process
            for process in processes
            if isinstance(process, Mapping) and str(process.get("id")) in declared
        ]
        if watched:
            live = self._build_executors(
                build_path,
                watched,
                self._build_schema_catalog(build_path),
                self._build_model_profiles(build_path),
                self._build_prompt_templates(build_path),
            )
            for process in watched:
                process_id = str(process["id"])
                executor = live.get(process_id)
                if not isinstance(executor, CallableExecutor | StochasticExecutor):
                    continue
                reference = executor_code_reference(process)
                package = _package_reference_parts(reference)
                if package is None:
                    continue
                _, entry = _package_declaration_entry(build_path, *package)
                declaration_id = str(entry.get("id", "")) if isinstance(entry, Mapping) else ""
                executor_overrides[process_id] = _ConformanceExecutor(
                    executor,
                    calls=calls,
                    process_id=process_id,
                    declaration_id=declaration_id,
                    reference=str(reference),
                )
        marked_process_ids = _marked_process_ids(processes)
        source_condition = {
            "id": str(source.get("condition_id", "base")),
            "factors": dict((source.get("condition") or {}).get("factors", {})),
        }
        effective_factors = self._branch_factors(protocol, source_condition, {})
        effective_condition = dict(source_condition)
        inherited_replication = int(source.get("replication", 1))
        self.create_run(
            self._replay_child_payload(
                source=source,
                source_run_id=run_id,
                build_ref=build_ref,
                child_run_id=child_run_id,
                mode=ReplayMode.FULL,
                boundary=None,
                justification=None,
                overrides=None,
                effective_factors=effective_factors,
                effective_condition=effective_condition,
                replication=inherited_replication,
                marked_process_ids=marked_process_ids,
            )
        )
        try:
            self.execute_run(
                child_run_id,
                executor_overrides=executor_overrides,
                _attempt_grants=attempt_grants or None,
            )
        except Exception:
            # A failed replay child settles ``failed`` and raises; a child that
            # did not settle stays ``created``. Both are returned with the child
            # record, so ``check_conformance`` can report which happened instead
            # of losing a child that never executed to an error.
            pass
        return {
            "source_run_id": run_id,
            "child_run_id": child_run_id,
            "child": self.get_run(child_run_id),
            "calls": calls,
        }

    def _compare_replay_result(self, child_run_id: str, source_run_id: str) -> dict[str, Any]:
        """Compare a completed full replay child with its source (note T6, d124).

        The result is ``matched`` only when every surface was read on both sides
        and compared equal, on a source that did not change while it was read.
        Each early exit returns ``not_comparable`` with its reason: the child's
        recorded unsupplied processes, a source that is not completed, a source
        with no committed state (an imported source, d124), a surface that
        cannot be read, and a source that changed. A read error never reaches
        the caller and never changes the child's status (Issue #333).
        """
        try:
            child = self._replay_read("state", "child", lambda: self.get_run(child_run_id))
            source = self._replay_read("state", "source", lambda: self.get_run(source_run_id))
        except _ReplaySurfaceUnreadable as exc:
            return {
                "status": "not_comparable",
                "reason": "surface_unreadable",
                "surface": exc.surface,
                "side": exc.side,
                "error": exc.error,
                "surfaces_compared": [],
                "differences": [],
            }
        manifest = source.get("manifest")
        origin = manifest.get("origin") if isinstance(manifest, Mapping) else None
        source_imported = isinstance(origin, Mapping)
        origin_id = origin.get("source_run_id") if isinstance(origin, Mapping) else None
        source_identity = (
            str(origin_id) if isinstance(origin_id, str) and origin_id else source_run_id
        )
        if "replay_unsupplied_processes" in child:
            listed = child["replay_unsupplied_processes"]
            return {
                "status": "not_comparable",
                "reason": "unsupplied_processes",
                "unsupplied_processes": (
                    sorted(str(item) for item in listed) if isinstance(listed, list | tuple) else []
                ),
                "source_imported": source_imported,
                "surfaces_compared": [],
            }
        if source.get("status") != "completed":
            return {
                "status": "not_comparable",
                "reason": "source_not_completed",
                "source_status": source.get("status"),
                "source_imported": source_imported,
                "surfaces_compared": [],
            }

        differences: list[dict[str, Any]] = []
        compared: list[str] = []
        state_missing = False
        current_surface, current_side = "state", "source"
        try:
            build_ref = source.get("build") or source.get("build_path")
            build_path = (
                self._replay_read("outcomes", "source", lambda: self.resolve_path(str(build_ref)))
                if build_ref
                else None
            )
            version_before = self._replay_read(
                "state", "source", lambda: self.get_run(source_run_id).get("version")
            )
            marker_before = self._replay_read(
                "events", "source", lambda: self.persistence.event_marker(source_run_id)
            )

            source_state = self._replay_read(
                "state", "source", lambda: self.persistence.latest_state(source_run_id)
            )
            if source_state is None:
                state_missing = True
            else:
                child_state = self._replay_read(
                    "state", "child", lambda: self.persistence.latest_state(child_run_id)
                )
                compared.append("state")
                if (
                    child_state is None
                    or child_state[0] != source_state[0]
                    or child_state[1] != source_state[1]
                ):
                    differences.append(
                        {
                            "surface": "state",
                            "source_state_version": source_state[0],
                            "child_state_version": (
                                None if child_state is None else child_state[0]
                            ),
                        }
                    )

            current_surface, current_side = "outcomes", "source"
            plan = self._replay_read("outcomes", "source", lambda: self._replay_plan(build_path))
            schemas = self._replay_read(
                "outcomes", "source", lambda: self._replay_build_schemas(build_path)
            )
            catalog_ids = self._replay_read(
                "datasets", "source", lambda: self._replay_artifact_catalog(build_path)
            )

            source_rows = self._replay_read(
                "outcomes", "source", lambda: self.evaluate_outcomes(source_run_id)
            )
            child_rows = self._replay_read(
                "outcomes", "child", lambda: self.evaluate_outcomes(child_run_id)
            )
            compared.append("outcomes")
            differences.extend(
                self._compare_replay_outcomes(
                    plan,
                    schemas,
                    source_rows,
                    child_rows,
                    source_identity,
                    child_run_id,
                    catalog_ids,
                )
            )

            current_surface, current_side = "datasets", "source"
            source_datasets = self._replay_read(
                "datasets", "source", lambda: self.run_datasets(source_run_id)
            )
            child_datasets = self._replay_read(
                "datasets", "child", lambda: self.run_datasets(child_run_id)
            )
            compared.append("datasets")
            differences.extend(
                self._compare_replay_datasets(
                    plan,
                    source_datasets,
                    child_datasets,
                    source_identity,
                    child_run_id,
                    catalog_ids,
                )
            )

            current_surface, current_side = "events", "source"
            source_events = self._replay_read(
                "events",
                "source",
                lambda: self._replay_event_projections(source_run_id, "source"),
            )
            child_events = self._replay_read(
                "events",
                "child",
                lambda: self._replay_event_projections(child_run_id, "child"),
            )
            compared.append("events")
            differences.extend(self._compare_replay_events(source_events, child_events))

            current_surface, current_side = "state", "source"
            version_after = self._replay_read(
                "state", "source", lambda: self.get_run(source_run_id).get("version")
            )
            current_surface, current_side = "events", "source"
            marker_after = self._replay_read(
                "events", "source", lambda: self.persistence.event_marker(source_run_id)
            )
            if version_after != version_before or marker_after != marker_before:
                return {
                    "status": "not_comparable",
                    "reason": "source_changed",
                    "source_imported": source_imported,
                    "surfaces_compared": compared,
                    "differences": differences,
                }
        except _ReplaySurfaceUnreadable as exc:
            return {
                "status": "not_comparable",
                "reason": "surface_unreadable",
                "surface": exc.surface,
                "side": exc.side,
                "error": exc.error,
                "source_imported": source_imported,
                "surfaces_compared": compared,
                "differences": differences,
            }
        except Exception as exc:  # noqa: BLE001 - a comparison error must not fail the child
            return {
                "status": "not_comparable",
                "reason": "surface_unreadable",
                "surface": current_surface,
                "side": current_side,
                "error": str(exc),
                "source_imported": source_imported,
                "surfaces_compared": compared,
                "differences": differences,
            }

        if state_missing:
            return {
                "status": "not_comparable",
                "reason": "source_state_missing",
                "source_imported": source_imported,
                "surfaces_compared": compared,
                "differences": differences,
            }
        if differences:
            return {
                "status": "mismatched",
                "source_imported": source_imported,
                "surfaces_compared": compared,
                "differences": differences,
            }
        return {
            "status": "matched",
            "source_imported": source_imported,
            "surfaces_compared": compared,
            "differences": [],
        }

    def _replay_result_mismatch_reason(
        self, source_run_id: str, result: Mapping[str, Any]
    ) -> dict[str, Any]:
        """The ``failed_by`` a ``mismatched`` full replay child records.

        The error names the source run and the first difference of each surface,
        and states how many differences the result holds; the full list stays in
        ``replay_result``. It is bounded to the 300 characters every
        ``failed_by`` error is cut to, so the count and the source id come first.
        """
        differences = [
            entry for entry in result.get("differences") or [] if isinstance(entry, Mapping)
        ]
        parts = [f"source '{source_run_id}' differs on {len(differences)} differences"]
        for surface in ("state", "outcomes", "datasets", "events"):
            entry = next((item for item in differences if item.get("surface") == surface), None)
            if entry is None:
                continue
            if surface == "state":
                parts.append(f"state version {entry.get('source_state_version')}")
            elif surface == "outcomes":
                parts.append(f"outcome {entry.get('outcome_id')}")
            elif surface == "datasets":
                parts.append(f"dataset {entry.get('dataset_id')}")
            else:
                parts.append(f"event {entry.get('process_id')} phase {entry.get('phase')}")
        reason = self._failed_by(None, RuntimeError("REPLAY_RESULT_MISMATCH: " + "; ".join(parts)))
        reason["kind"] = _REPLAY_RESULT_MISMATCH
        return reason

    @staticmethod
    def _replay_read(surface: str, side: str, reader: Callable[[], Any]) -> Any:
        """Run one comparison read, naming its surface and side when it fails."""
        try:
            return reader()
        except _ReplaySurfaceUnreadable:
            raise
        except Exception as exc:
            raise _ReplaySurfaceUnreadable(surface, side, str(exc)) from exc

    @staticmethod
    def _replay_plan(build_path: Path | None) -> dict[str, Any]:
        if build_path is None:
            return {"outcomes": [], "datasets": []}
        return compile_outcome_plan(build_path)

    @staticmethod
    def _replay_build_schemas(build_path: Path | None) -> dict[str, Any]:
        if build_path is None:
            return {}
        path = build_path / "schemas.json"
        if not path.is_file():
            return {}
        schemas = json.loads(path.read_text())
        return schemas if isinstance(schemas, dict) else {}

    @staticmethod
    def _replay_artifact_catalog(build_path: Path | None) -> tuple[str, ...]:
        if build_path is None:
            return ()
        path = build_path / "artifact_catalog.json"
        if not path.is_file():
            return ()
        entries = json.loads(path.read_text())
        return tuple(
            sorted(
                {
                    str(entry["id"])
                    for entry in entries
                    if isinstance(entry, Mapping) and entry.get("id")
                }
            )
        )

    @staticmethod
    def _compare_replay_outcomes(
        plan: Mapping[str, Any],
        schemas: Mapping[str, Any],
        source_rows: Iterable[Mapping[str, Any]],
        child_rows: Iterable[Mapping[str, Any]],
        source_identity: str,
        child_identity: str,
        catalog_ids: tuple[str, ...],
    ) -> list[dict[str, Any]]:
        """Compare outcome relations by their declared id, in returned order."""
        definitions = [
            definition
            for definition in plan.get("outcomes") or []
            if isinstance(definition, Mapping) and definition.get("id")
        ]
        declared = {str(definition["id"]) for definition in definitions}
        study_fields = {
            str(definition["id"]): _replay_outcome_study_fields(definition, schemas)
            for definition in definitions
        }

        def grouped(rows: Iterable[Mapping[str, Any]]) -> dict[str, list[Mapping[str, Any]]]:
            relations: dict[str, list[Mapping[str, Any]]] = {}
            for row in rows or []:
                if not isinstance(row, Mapping):
                    continue
                relations.setdefault(str(row.get("outcome_id") or ""), []).append(row)
            return relations

        left = grouped(source_rows)
        right = grouped(child_rows)
        differences: list[dict[str, Any]] = []
        for outcome_id in sorted(declared | set(left) | set(right)):
            fields = study_fields.get(outcome_id, frozenset())
            try:
                source_relation = [
                    _replay_mapped_row(row, source_identity, catalog_ids, fields)
                    for row in left.get(outcome_id, [])
                ]
            except Exception as exc:  # noqa: BLE001 - name the side that failed
                raise _ReplaySurfaceUnreadable("outcomes", "source", str(exc)) from exc
            try:
                child_relation = [
                    _replay_mapped_row(row, child_identity, catalog_ids, fields)
                    for row in right.get(outcome_id, [])
                ]
            except Exception as exc:  # noqa: BLE001 - name the side that failed
                raise _ReplaySurfaceUnreadable("outcomes", "child", str(exc)) from exc
            if source_relation == child_relation:
                continue
            entry: dict[str, Any] = {"surface": "outcomes", "outcome_id": outcome_id}
            if source_relation and not child_relation:
                entry["side"] = "source"
            elif child_relation and not source_relation:
                entry["side"] = "child"
            differences.append(entry)
        return differences

    @staticmethod
    def _compare_replay_datasets(
        plan: Mapping[str, Any],
        source_pair: tuple[Mapping[str, list[dict[str, Any]]], Mapping[str, Any]],
        child_pair: tuple[Mapping[str, list[dict[str, Any]]], Mapping[str, Any]],
        source_identity: str,
        child_identity: str,
        catalog_ids: tuple[str, ...],
    ) -> list[dict[str, Any]]:
        """Compare dataset tables and their dictionary entries by dataset id."""
        definitions = {
            str(definition["id"]): definition
            for definition in plan.get("datasets") or []
            if isinstance(definition, Mapping) and definition.get("id")
        }
        source_tables, source_dictionary = source_pair
        child_tables, child_dictionary = child_pair
        differences: list[dict[str, Any]] = []
        for dataset_id in sorted(set(source_tables) | set(child_tables)):
            if (dataset_id in source_tables) != (dataset_id in child_tables):
                differences.append({"surface": "datasets", "dataset_id": dataset_id})
                continue
            fields = _replay_dataset_study_fields(definitions.get(dataset_id, {}))
            try:
                source_rows = [
                    _replay_mapped_row(row, source_identity, catalog_ids, fields)
                    for row in source_tables.get(dataset_id, [])
                    if isinstance(row, Mapping)
                ]
            except Exception as exc:  # noqa: BLE001 - name the side that failed
                raise _ReplaySurfaceUnreadable("datasets", "source", str(exc)) from exc
            try:
                child_rows = [
                    _replay_mapped_row(row, child_identity, catalog_ids, fields)
                    for row in child_tables.get(dataset_id, [])
                    if isinstance(row, Mapping)
                ]
            except Exception as exc:  # noqa: BLE001 - name the side that failed
                raise _ReplaySurfaceUnreadable("datasets", "child", str(exc)) from exc
            if source_rows != child_rows:
                differences.append({"surface": "datasets", "dataset_id": dataset_id})
                continue
            source_entry = _replay_mapped_dictionary(source_dictionary.get(dataset_id), fields)
            child_entry = _replay_mapped_dictionary(child_dictionary.get(dataset_id), fields)
            if source_entry != child_entry:
                differences.append({"surface": "datasets", "dataset_id": dataset_id})
        return differences

    def _replay_event_projections(self, run_id: str, side: str) -> list[dict[str, Any]]:
        """Each committed event on its six-part projection (Issue #333, criterion 5)."""
        artifacts = self.persistence.list_artifacts(run_id)
        payloads: dict[str, Mapping[str, Any]] = {}
        declared: list[tuple[str, Mapping[str, Any]]] = []
        for artifact in artifacts:
            artifact_id = str(artifact.get("artifact_id") or "")
            raw = artifact.get("payload")
            payload: Any
            try:
                if isinstance(raw, Mapping):
                    payload = dict(raw)
                elif isinstance(raw, str | bytes | bytearray):
                    payload = json.loads(raw)
                else:
                    raise ValueError("payload is not an object")
            except (TypeError, ValueError, UnicodeDecodeError) as exc:
                raise _ReplaySurfaceUnreadable(
                    "events", side, f"artifact {artifact_id!r} could not be read: {exc}"
                ) from exc
            if not isinstance(payload, Mapping):
                raise _ReplaySurfaceUnreadable(
                    "events", side, f"artifact {artifact_id!r} is not an object"
                )
            payloads[artifact_id] = payload
            catalog_id = payload.get("declared_artifact_id")
            if isinstance(catalog_id, str):
                declared.append((catalog_id, payload))
        declared.sort(key=lambda item: item[0])
        projections: list[dict[str, Any]] = []
        events = self.persistence.iter_events(
            run_id,
            exclude_fields=(
                "state_delta",
                "metadata",
                "context",
                "events",
                "scheduling_effects",
            ),
        )
        for event in events:
            kind = str(event.get("kind") or "")
            output_digest: str | None = None
            if kind == "process_completed":
                event_id = str(event.get("event_id") or "")
                attempt = payloads.get(event_id)
                outputs = attempt.get("outputs") if attempt is not None else None
                if not isinstance(outputs, Mapping):
                    raise _ReplaySurfaceUnreadable(
                        "events",
                        side,
                        f"process_completed event {event_id!r} has no attempt artifact",
                    )
                combined: dict[str, Any] = {"outputs": dict(outputs)}
                for catalog_id, payload in declared:
                    if str(payload.get("producer_event") or "") == event_id:
                        combined[catalog_id] = payload.get("value")
                output_digest = hashlib.sha256(_replay_canonical(combined).encode()).hexdigest()
            actors = event.get("actors")
            projections.append(
                {
                    "process_id": event.get("process_id"),
                    "actors": list(actors) if isinstance(actors, list | tuple) else [],
                    "phase": event.get("phase"),
                    "kind": kind,
                    "state_version": event.get("state_version"),
                    "output_digest": output_digest,
                }
            )
        return sorted(projections, key=_replay_canonical)

    @staticmethod
    def _compare_replay_events(
        source_projections: list[dict[str, Any]],
        child_projections: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Compare the sorted projections; name what only one side committed."""
        try:
            source_keys = [_replay_canonical(item) for item in source_projections]
        except Exception as exc:  # noqa: BLE001 - name the side that failed
            raise _ReplaySurfaceUnreadable("events", "source", str(exc)) from exc
        try:
            child_keys = [_replay_canonical(item) for item in child_projections]
        except Exception as exc:  # noqa: BLE001 - name the side that failed
            raise _ReplaySurfaceUnreadable("events", "child", str(exc)) from exc
        if source_keys == child_keys:
            return []

        def counts(keys: Iterable[str]) -> dict[str, int]:
            counted: dict[str, int] = {}
            for key in keys:
                counted[key] = counted.get(key, 0) + 1
            return counted

        source_counts = counts(source_keys)
        child_counts = counts(child_keys)
        differences: list[dict[str, Any]] = []
        for projection, key in zip(source_projections, source_keys, strict=True):
            if source_counts[key] > child_counts.get(key, 0):
                differences.append(
                    {
                        "surface": "events",
                        "process_id": projection.get("process_id"),
                        "phase": projection.get("phase"),
                        "side": "source",
                    }
                )
        for projection, key in zip(child_projections, child_keys, strict=True):
            if child_counts[key] > source_counts.get(key, 0):
                differences.append(
                    {
                        "surface": "events",
                        "process_id": projection.get("process_id"),
                        "phase": projection.get("phase"),
                        "side": "child",
                    }
                )
        return differences

    def _replay_executor_plan(
        self,
        source_run_id: str,
        mode: ReplayMode,
        boundary: str | None,
        child_run_id: str,
    ) -> tuple[dict[str, Any], dict[str, int]]:
        """Build a replay child's executor overrides and attempt grants.

        The one builder both ``replay_run`` and a later execution of a replay
        child use: the recorded outputs, the frozen keys, the prefix and the
        grant are read from the source's committed rows, so a child continued
        after an interruption runs with what it was started with. A stored
        boundary that no longer resolves against the source raises the
        ``REPLAY_BOUNDARY…`` refusal ``replay_run`` raises today; the caller
        decides how to report it.
        """
        if mode not in {ReplayMode.FULL, ReplayMode.PARTIAL, ReplayMode.BRANCH}:
            raise ValueError(
                f"REPLAY_CONFIGURATION_INVALID: {mode.value} replay makes no replay child"
            )
        if mode in {ReplayMode.PARTIAL, ReplayMode.BRANCH} and not boundary:
            raise ValueError(
                f"REPLAY_CONFIGURATION_INVALID: {mode.value} replay requires a boundary"
            )
        source = self.get_run(source_run_id)
        build_ref = source.get("build") or source.get("build_path")
        if not build_ref:
            raise ValueError("REPLAY_SOURCE_MISSING: source run has no compiled build")
        build_path = self.resolve_path(build_ref)
        StudyCompiler.verify_build(build_path)
        processes = json.loads((build_path / "processes.json").read_text())
        process_ids = {str(process["id"]) for process in processes}
        dependency_map = {
            str(process["id"]): list(process.get("dependencies", {}).get("after", []))
            for process in processes
        }
        _, phase_boundary, event_boundary, frozen_processes = self._normalize_boundary(
            mode, boundary, process_ids, dependency_map
        )
        # A phase boundary beyond the source's executed phases has no retained
        # evidence; the source can only gain phases, so a boundary valid when
        # the child was made still holds, and one that does not is refused the
        # same way replay_run refuses it.
        if phase_boundary is not None and mode in {ReplayMode.PARTIAL, ReplayMode.BRANCH}:
            executed_phases = {int(e.get("phase", 0)) for e in self.trace_run(source_run_id)}
            if not executed_phases:
                raise ValueError(
                    "REPLAY_BOUNDARY_UNSUPPORTED: source run has no executed "
                    f"phases; there is no checkpoint evidence for phase boundary {phase_boundary}"
                )
            if phase_boundary > (max(executed_phases) + 1):
                raise ValueError(
                    "REPLAY_BOUNDARY_UNSUPPORTED: phase boundary "
                    f"{phase_boundary} is beyond the source run's executed phases "
                    f"(max {max(executed_phases)})"
                )
        # Recorded substitution must cover every executor that invokes an
        # LLM — generative AND semantic-evaluator — so FULL replay never makes
        # a fresh provider call for either.
        llm_ids = {
            str(process["id"])
            for process in processes
            if process.get("executor", {}).get("mode") in {"generative", "semantic-evaluator"}
        }
        recorded = self._recorded_process_outputs(source_run_id, ())
        frozen_keys = self._frozen_invocation_keys(
            source_run_id,
            recorded,
            phase_boundary=phase_boundary,
            event_boundary=event_boundary,
        )
        # The invocations a partial or branch replay serves from recordings. The
        # prefix gets the same allowance full replay computes, but only for
        # these; the live suffix starts at the declared limit. An invocation the
        # records cannot carry as far as the source got is refused here, before
        # any child run exists.
        prefix: set[tuple[str, tuple[str, ...], int | float]] = set()
        if mode in {ReplayMode.PARTIAL, ReplayMode.BRANCH}:
            prefix = self._prefix_invocation_coordinates(
                source_run_id,
                phase_boundary=phase_boundary,
                event_boundary=event_boundary,
                frozen_processes=frozen_processes,
            )
            self._refuse_unreachable_prefix_attempts(source_run_id, processes, prefix=prefix)
        if mode == ReplayMode.FULL and self._stored_replay_lineage(source_run_id) is not None:
            # An imported replay child has no replay_of to follow for the grant
            # its ancestor earned, so a FULL replay must be refused by the
            # ancestor's name before any child or executor exists.
            self._refuse_unreachable_full_attempts(source_run_id, processes)
        # The phase up to which an unrecorded generative invocation counts as
        # inside the frozen prefix. A phase boundary states it directly; an
        # event boundary resolves to the phase that event was committed in.
        guard_phase: int | None = phase_boundary
        if guard_phase is None and event_boundary is not None:
            for event in self.trace_run(source_run_id):
                if str(event.get("event_id", "")) == event_boundary:
                    guard_phase = int(event.get("phase", 0))
                    break
        executor_overrides: dict[str, Any] = {}
        if mode == ReplayMode.FULL:
            # FULL reuses recorded invocations for the complete
            # trajectory and fails if required records are unavailable.
            missing = sorted(llm_ids - set(recorded))
            if missing:
                raise ValueError(
                    "REPLAY_EVIDENCE_INCOMPLETE: full replay requires recorded "
                    "invocations for: " + ", ".join(missing)
                )
            for process_id in sorted(llm_ids):
                executor_overrides[process_id] = _RecordedExecutor(
                    recorded[process_id]
                    if isinstance(recorded[process_id], list)
                    else [
                        {
                            "outputs": recorded[process_id],
                            "phase": 0,
                            "attempt": 1,
                            "actors": (),
                            "order": 0,
                        }
                    ],
                    source_run_id=source_run_id,
                    process_id=process_id,
                )
        # Built lazily: the live executors a replay child would otherwise use.
        live_executors: dict[str, Any] | None = None

        def _live(process_id: str) -> Any:
            nonlocal live_executors
            if live_executors is None:
                live_executors = self._build_executors(
                    build_path,
                    processes,
                    self._build_schema_catalog(build_path),
                    self._build_model_profiles(build_path),
                    self._build_prompt_templates(build_path),
                )
            return live_executors.get(process_id)

        for process in processes:
            process_id = str(process["id"])
            if mode == ReplayMode.FULL:
                continue
            guard_boundary = (
                guard_phase
                if mode in {ReplayMode.PARTIAL, ReplayMode.BRANCH}
                and guard_phase is not None
                and process_id in llm_ids
                else None
            )
            if process_id not in recorded:
                # No recorded evidence at all. Its live executor would still be
                # installed, so guard the frozen prefix explicitly.
                if guard_boundary is not None:
                    executor_overrides[process_id] = _FrozenPrefixGuard(
                        _live(process_id),
                        source_run_id=source_run_id,
                        process_id=process_id,
                        phase_boundary=guard_boundary,
                        inclusive=phase_boundary is None,
                    )
                continue
            if mode in {ReplayMode.PARTIAL, ReplayMode.BRANCH}:
                if phase_boundary is not None or event_boundary is not None:
                    records = [dict(r) for r in recorded[process_id]]
                    matching = [
                        r
                        for r in records
                        if (process_id, r["phase"], r["attempt"], r["actors"]) in frozen_keys
                    ]
                    # Every invocation the SOURCE performed, frozen or not. An
                    # invocation the source made after the boundary re-executes
                    # live; one it never made is a divergence if it lands inside
                    # the prefix. Source position does not survive a branch, so
                    # a recorded suffix process is still bound by the boundary.
                    known = {(r["phase"], r["attempt"], r["actors"]) for r in records}
                    if not matching:
                        if guard_boundary is not None:
                            executor_overrides[process_id] = _SelectiveExecutor(
                                [],
                                frozen_keys=set(),
                                fallback=_live(process_id),
                                source_run_id=source_run_id,
                                process_id=process_id,
                                phase_boundary=guard_boundary,
                                inclusive=phase_boundary is None,
                                known_keys=known,
                            )
                        continue
                    executor_overrides[process_id] = _SelectiveExecutor(
                        matching,
                        known_keys=known,
                        phase_boundary=guard_boundary,
                        inclusive=phase_boundary is None,
                        frozen_keys={(r["phase"], r["attempt"], r["actors"]) for r in matching},
                        fallback=_live(process_id),
                        source_run_id=source_run_id,
                        process_id=process_id,
                    )
                    continue
                if process_id not in frozen_processes:
                    continue
            executor_overrides[process_id] = (
                _RecordedExecutor(
                    recorded[process_id],
                    source_run_id=source_run_id,
                    process_id=process_id,
                )
                if isinstance(recorded[process_id], list)
                else _RecordedExecutor(
                    [
                        {
                            "outputs": recorded[process_id],
                            "phase": 0,
                            "attempt": 1,
                            "actors": (),
                            "order": 0,
                        }
                    ],
                    source_run_id=source_run_id,
                    process_id=process_id,
                )
            )
        # FULL reproduces the whole recorded trajectory from recordings, so its
        # grant covers every invocation. PARTIAL and BRANCH replay only the
        # frozen prefix, so they get the same allowance restricted to it; the
        # suffix is re-executed live and starts at the declared limit.
        if mode == ReplayMode.FULL:
            attempt_grants = self._replay_attempt_grants(source_run_id, child_run_id)
        elif mode in {ReplayMode.PARTIAL, ReplayMode.BRANCH}:
            attempt_grants = self._replay_attempt_grants(source_run_id, child_run_id, prefix=prefix)
        else:
            attempt_grants = {}
        return executor_overrides, attempt_grants

    def _recorded_process_outputs(
        self, run_id: str, artifact_ids: tuple[str, ...]
    ) -> dict[str, Any]:
        """Per-invocation recorded outputs keyed by process ID.

        Replay substitutions are keyed by the invocation coordinates
        (phase, attempt, actors) recorded with each committed artifact, so a
        process that ran for multiple rounds/actors replays each invocation
        with its own recorded output instead of the last one.
        """
        recorded: dict[str, Any] = {}
        effects = self._committed_effects(run_id)
        for artifact in self.artifacts_for_run(run_id):
            if artifact_ids and artifact["artifact_id"] not in artifact_ids:
                continue
            payload = artifact["payload"]
            if not isinstance(payload, dict) or "outputs" not in payload:
                continue
            process_id = str(payload.get("process_id", ""))
            if not process_id:
                continue
            entry = {
                "outputs": payload["outputs"],
                "phase": int(payload.get("phase", 0)),
                "attempt": int(payload.get("attempt", 1)),
                "actors": tuple(str(item) for item in payload.get("actors", [])),
                "order": len(recorded.get(process_id, [])),
            }
            committed = effects.get(
                (str(payload.get("invocation_id", "")), int(payload.get("attempt", 1)))
            )
            if committed:
                entry.update(committed)
            recorded.setdefault(process_id, []).append(entry)
        return recorded

    def _replay_attempt_grants(
        self,
        run_id: str,
        child_run_id: str,
        *,
        prefix: set[tuple[str, tuple[str, ...], int | float]] | None = None,
    ) -> dict[str, int]:
        """The lineage's attempt grants, keyed by the replay child's invocation ids.

        An invocation that exhausted its attempts on invalid output committed
        one ``process_failed`` row carrying ``metadata.exhausted ==
        "output_invalid"`` per pause, and each pause granted it ``max_attempts``
        more attempts on resume. A failed attempt commits no artifact, so a full
        replay fails those attempts with ``REPLAY_RECORD_MISSING`` and then must
        be allowed as far as the source got.

        A replay child is a new run whose ledger has no marker of its own, so
        replaying that child must find the allowance its ancestors earned. The
        count is therefore read along the whole chain of ``replay_of`` links,
        from the source back through its ancestors. A ``full`` link passes on
        the parent's lineage whole: a full replay child was granted whatever its
        own lineage earned. A ``partial`` or ``branch`` link re-executed only
        its frozen prefix from recordings and its suffix live, so it passes on
        the parent's lineage restricted to the invocations inside that link's
        prefix; a marker the link's own live suffix earned is its own and no
        marker of the parent's is added for it. Restrictions compose: a count
        from far up the lineage reaches the child only if it lies inside every
        partial or branch prefix between them. An ``artifact`` link, a missing
        parent and a boundary that cannot be resolved against its parent
        contribute nothing and end the walk, as for ``_resolve_seed_scheme``; a
        cyclic lineage is refused. Only committed rows are read; the child
        writes no marker, and ``RunController._attempt_limit`` remains the one
        rule that reads the result.

        A partial or branch replay's frozen prefix re-executes from recordings,
        so it gets that same allowance, restricted by ``prefix`` to the
        invocations inside its own boundary: an invocation the child re-executes
        live is a new realisation and starts at the declared limit.
        """
        counts = self._replay_attempt_grant_counts(run_id)
        if prefix is not None:
            counts = {key: count for key, count in counts.items() if key in prefix}
        return {
            _invocation_id_for(child_run_id, process_id, actors, phase): count
            for (process_id, actors, phase), count in counts.items()
        }

    def _replay_link_prefix(
        self, link: Mapping[str, Any], parent_id: str
    ) -> set[tuple[str, tuple[str, ...], int | float]] | None:
        """The invocations a stored partial or branch link copied from its parent.

        The link's stored ``replay_mode`` and ``replay_boundary`` are parsed by
        the one boundary parser, and its prefix is read from the parent's
        committed rows by the one prefix rule. ``None`` means the link cannot be
        resolved against its parent -- the parent's record is gone, or its
        boundary names an event the parent's trace does not hold -- so the link
        contributes nothing and ends the walk. The walk never raises a boundary
        error of its own.
        """
        boundary = link.get("replay_boundary")
        if not isinstance(boundary, str) or not boundary:
            return None
        try:
            mode = ReplayMode(str(link.get("replay_mode")))
        except ValueError:
            return None
        try:
            self.get_run(parent_id)
        except NotFoundError:
            return None
        # A process selection is dependency-closed when the link is made, and
        # its names are the processes the prefix freezes. Parsing the boundary
        # here only has to recover its parts, not re-validate the link.
        process_ids = {name.strip() for name in boundary.split(",") if name.strip()}
        try:
            _, phase_boundary, event_boundary, frozen_processes = self._normalize_boundary(
                mode, boundary, process_ids
            )
            return self._prefix_invocation_coordinates(
                parent_id,
                phase_boundary=phase_boundary,
                event_boundary=event_boundary,
                frozen_processes=frozen_processes,
            )
        except ValueError:
            return None

    def _replay_attempt_grant_counts(
        self, run_id: str
    ) -> dict[tuple[str, tuple[str, ...], int | float], int]:
        """Count each invocation's ``output_invalid`` markers along the readable lineage.

        A ``full`` link passes on its parent's lineage whole; a ``partial`` or
        ``branch`` link passes on only the part inside its own frozen prefix,
        and the prefixes compose along the chain. A missing ancestor, an
        artifact link or an unresolvable boundary ends the walk, and a cyclic
        lineage is refused.
        """
        counts: dict[tuple[str, tuple[str, ...], int | float], int] = {}
        current_id = run_id
        seen: set[str] = set()
        # The coordinates an ancestor may contribute: ``None`` until a partial
        # or branch link restricts them, then the intersection of every such
        # link's prefix between the child and that ancestor.
        allowed: set[tuple[str, tuple[str, ...], int | float]] | None = None
        while True:
            if current_id in seen:
                raise ValueError("REPLAY_LINEAGE_INVALID: cyclic attempt-grant lineage")
            seen.add(current_id)
            try:
                current = self.get_run(current_id)
            except NotFoundError:
                # An imported ancestor's record is not in this workspace: the
                # walk stops at it, as the seed-scheme walk does.
                break
            for event in self.trace_run(current_id, evidence=False):
                if event.get("kind") != "process_failed":
                    continue
                if (event.get("metadata") or {}).get("exhausted") != "output_invalid":
                    continue
                process_id = str(event.get("process_id") or "")
                if not process_id:
                    continue
                # The same coordinates the child's controller spells into its
                # invocation id, read from the row, never parsed out of an id.
                key = (
                    process_id,
                    tuple(str(actor) for actor in event.get("actors") or ()),
                    event.get("phase", 0),
                )
                if allowed is not None and key not in allowed:
                    continue
                counts[key] = counts.get(key, 0) + 1
            parent = str(current.get("replay_of") or "")
            if not parent:
                break
            mode = str(current.get("replay_mode") or "")
            if mode == ReplayMode.FULL.value:
                current_id = parent
                continue
            if mode in {ReplayMode.PARTIAL.value, ReplayMode.BRANCH.value}:
                if parent in seen:
                    raise ValueError("REPLAY_LINEAGE_INVALID: cyclic attempt-grant lineage")
                prefix = self._replay_link_prefix(current, parent)
                if prefix is None:
                    break
                allowed = prefix if allowed is None else allowed & prefix
                current_id = parent
                continue
            break
        return counts

    def _committed_effects(self, run_id: str) -> dict[tuple[str, int], dict[str, Any]]:
        """The consequences each recorded invocation actually committed.

        Outputs alone do not describe an invocation: its state changes, emitted
        events and scheduling effects are what the run carried forward. Replaying
        outputs only made a frozen prefix drop those consequences — a state
        transition that produced no artifact value replayed as a no-op, so a
        partial replay silently ended in a different state than its source while
        reporting success.
        """
        committed: dict[tuple[str, int], dict[str, Any]] = {}
        for event in self.trace_run(run_id, evidence=False):
            if event.get("kind") != "process_completed":
                continue
            invocation = str(event.get("invocation_id", ""))
            if not invocation:
                continue
            delta = event.get("state_delta")
            # Every entry is replayed, None included. The state store only ever
            # assigns -- it has no operation that deletes a field -- so a None in
            # a committed delta is a value the run assigned, and dropping it made
            # the replay end in a different state than its source.
            state_effects = dict(delta) if isinstance(delta, Mapping) else {}
            committed[(invocation, int(event.get("attempt", 1)))] = {
                "state_effects": state_effects,
                "events": tuple(
                    dict(item) for item in event.get("events", []) if isinstance(item, Mapping)
                ),
                "scheduling_effects": tuple(
                    dict(item)
                    for item in event.get("scheduling_effects", [])
                    if isinstance(item, Mapping)
                ),
            }
        return committed

    def _duckdb_outcome_rows(
        self, plan: OutcomePlan, rows: list[dict[str, Any]]
    ) -> tuple[list[dict[str, Any]], str] | None:
        """DuckDB as the default aggregate engine when enabled (AW-11).

        Opt-in via ``GENESIS_USE_DUCKDB=1``: aggregate plans with a single
        grouping key evaluate through DuckDB; any conversion or schema drift
        falls back to the in-process engine for exact parity.
        """
        if os.environ.get("GENESIS_USE_DUCKDB", "0") != "1":
            return None
        if plan.operation != "aggregate" or plan.window is not None or not rows:
            return None
        # The SQL path has no missingness policy: it always excludes nulls.
        # Running it for a plan that declares "zero" would report a different
        # number for the same declared measurement depending on an environment
        # variable, so that plan stays on the in-process engine.
        if plan.missingness != "exclude":
            return None
        if plan.filters or plan.count_rows:
            return None
        self.last_outcome_engine = "python"
        declared_keys = (
            (plan.group_by,) if isinstance(plan.group_by, str) else tuple(plan.group_by or ())
        )
        # The SQL path groups by a single column. A multi-key grouping passed
        # through it silently lost its grouping entirely and pooled every
        # condition into one row, so those plans stay on the in-process engine.
        if len(declared_keys) > 1:
            return None
        group_key = declared_keys[0] if declared_keys else None
        from genesis.analysis import _duckdb_is_exact

        # Only calls DuckDB answers byte-for-byte take its path; anything else
        # stays in-process and is labelled so.
        if not _duckdb_is_exact(rows, select=plan.select, op=plan.aggregation, group_by=group_key):
            return None
        try:
            from genesis.analysis import duckdb_aggregate

            return duckdb_aggregate(
                _parquet_safe(rows),
                select=plan.select,
                op=plan.aggregation,
                group_by=group_key,
            ), "duckdb"
        except Exception:
            self.last_outcome_engine = "python"
            return None

    # How long a run's execution lease lasts without renewal; renewed every quarter.
    LEASE_TTL_SECONDS = 120.0

    # The build files that determine what a run did. An analysis build may
    # differ from a run's build only outside these.
    _EXECUTION_DEFINING_FILES = (
        "processes.json",
        "process_graph.json",
        "context_policies.json",
        "state_model.json",
        "artifact_catalog.json",
        "protocol.json",
        "schemas.json",
        "prompt_templates.json",
        "initialization.json",
    )

    def _analysis_build(self, run_build: Path, analysis_build: str | Path) -> Path:
        """A build whose outcome plan may be applied to a run of ``run_build``.

        What a study measures may be revised after its runs; what it ran may
        not. So another build is accepted only if every file that determined
        execution is byte-identical to the run's build.
        """
        candidate = self.resolve_path(analysis_build)
        StudyCompiler.verify_build(candidate)
        differing = [
            name
            for name in self._EXECUTION_DEFINING_FILES
            if (run_build / name).is_file() != (candidate / name).is_file()
            or (
                (run_build / name).is_file()
                and _file_digest(run_build / name) != _file_digest(candidate / name)
            )
        ]
        if differing:
            raise ValueError(
                "ANALYSIS_BUILD_MISMATCH: the analysis build differs from the run's build in "
                f"what determined execution ({', '.join(differing)}); only outcomes, datasets "
                "and traces may change"
            )
        return candidate

    def evaluate_outcomes(
        self,
        run_id: str,
        *,
        datasets_out: dict[str, list[dict[str, Any]]] | None = None,
        analysis_build: str | Path | None = None,
    ) -> list[dict[str, Any]]:
        """Evaluate a run's outcomes; ``datasets_out`` also receives its datasets.

        The declared datasets are built on the way to the outcomes. Export needs
        exactly those rows, so they are handed back rather than built twice.
        """
        run = self.get_run(run_id)
        if "imported_outcomes" in run:
            return cast(list[dict[str, Any]], run["imported_outcomes"])
        build_ref = run.get("build") or run.get("build_path")
        if not build_ref:
            # Imported runs may carry only the build identity (build_hash), not
            # the path; resolve the path from the recorded build registry.
            build_hash = (run.get("manifest") or {}).get("build_hash")
            if build_hash:
                row = self.persistence.connection.execute(
                    "SELECT payload_json FROM study_builds WHERE build_hash=?", (build_hash,)
                ).fetchone()
                if row:
                    try:
                        build_path = json.loads(row[0]).get("path")
                    except (TypeError, json.JSONDecodeError):
                        build_path = None
                    if build_path:
                        build_ref = str(build_path)
        if not build_ref:
            return []
        build_path = self.resolve_path(build_ref)
        if analysis_build is not None:
            build_path = self._analysis_build(build_path, analysis_build)
        outcome_plan = compile_outcome_plan(build_path)
        definitions = outcome_plan["outcomes"]
        schema_catalog = self._build_schema_catalog(build_path)
        # A build compiled before the package dialect was tightened cannot bind
        # a catalog. Refusing to read it at all would make already-recorded,
        # integrity-verified evidence unevaluable and unexportable, so the
        # catalog is optional here exactly as it is on the execution path; an
        # outcome that actually asks for schema validation is refused below by
        # name, so nothing is silently left unvalidated.
        outcome_catalog: PackageSchemaCatalog | None = None
        catalog_error: str | None = None
        if schema_catalog:
            try:
                outcome_catalog = PackageSchemaCatalog(schema_catalog)
            except SchemaValidationError as exc:
                catalog_error = str(exc)
        drop_fields, artifact_drop = self._unused_evidence_fields(outcome_plan)
        excluded = set(drop_fields)
        run_events = list(run.get("events", []) or [])

        def event_stream() -> Iterator[dict[str, Any]]:
            """A fresh walk of the ledger, projected as the analysis rows.

            The same rows ``trace_run(evidence=False, drop=unused)`` returns,
            yielded one at a time rather than returned as a list (OUT-001). The
            ledger dominated outcome memory: 91% of what evaluation reads is
            ``state_delta``, and it is load-bearing -- forcing it out zeroes
            every outcome -- so it cannot be projected away, only streamed.
            """
            for event in self.persistence.iter_events(run_id, exclude_fields=drop_fields):
                row = {key: value for key, value in event.items() if key not in excluded}
                row["time"] = event.get("phase", 0)
                yield row
            for event in run_events:
                row = {key: value for key, value in event.items() if key not in excluded}
                row["time"] = event.get("phase", 0)
                yield row

        # One walk builds the small projections the rest of the path needs, so
        # no consumer holds the whole ledger to reach a few scalar fields.
        annotation_rows: list[dict[str, Any]] = []
        lineage_rows: list[dict[str, Any]] = []
        for row in event_stream():
            annotation_rows.append(
                {
                    "event_id": row.get("event_id"),
                    "invocation_id": row.get("invocation_id"),
                    "kind": row.get("kind"),
                    "phase": row.get("phase"),
                    "state_version": row.get("state_version"),
                    "commit_order": row.get("commit_order"),
                }
            )
            lineage_rows.append(
                {
                    "event_id": row.get("event_id"),
                    "invocation_id": row.get("invocation_id"),
                    "process_id": row.get("process_id"),
                    "phase": row.get("phase", 0),
                    "parent_events": row.get("parent_events", []),
                }
            )

        def artifact_records() -> Iterator[dict[str, Any]]:
            return self.iter_artifacts_for_run(run_id, evidence=True, drop=artifact_drop)

        # The declared ids are a handful of strings; finding them does not
        # require the payloads that carry them to stay resident.
        declared_ids = {
            str(payload["declared_artifact_id"])
            for artifact in artifact_records()
            if isinstance((payload := artifact["payload"]), dict)
            and isinstance(payload.get("declared_artifact_id"), str)
        }

        def artifact_row_stream() -> Iterator[dict[str, Any]]:
            for artifact in artifact_records():
                row = _artifact_row(artifact, run_id, run, declared_ids)
                if row is not None:
                    yield row

        # Only the declared relations are grouped, so only those rows are held.
        artifact_sources: dict[str, list[dict[str, Any]]] = {}
        for artifact in artifact_records():
            payload = artifact["payload"]
            declared_id = payload.get("declared_artifact_id") if isinstance(payload, dict) else None
            if not isinstance(declared_id, str):
                continue
            row = _artifact_row(artifact, run_id, run, declared_ids)
            if row is not None:
                artifact_sources.setdefault(declared_id, []).append(row)

        def state_stream() -> Iterator[dict[str, Any]]:
            """The round snapshots, one at a time.

            This is the largest thing left in outcome memory: one accumulated
            snapshot per round, and an accumulated snapshot grows with
            population x horizon. Holding forty of them is what a long run
            costs; producing them one at a time is what an outcome needs.
            """
            yield from self._iter_round_annotated_state(run_id, run, annotation_rows)

        # OUT-005: generic outcome derivation. When the outcome plan declares
        # datasets, rows are materialized ONCE by the fixed operation registry
        # and exposed under the dataset ids; raw event rows are never enlarged
        # by derived rows, so an outcome counting events counts exactly the
        # raw evidence without double-counting. The legacy flat-row
        # synthesis remains for packages that predate the datasets contract.
        dataset_rows: dict[str, list[dict[str, Any]]] = {}
        if outcome_plan.get("datasets"):
            dataset_rows = materialize_datasets(
                outcome_plan,
                # Factories, not lists: listing all three first held the whole
                # ledger, every artifact and every round snapshot at once.
                {
                    "events": event_stream,
                    "artifacts": artifact_records,
                    "state": state_stream,
                },
            )
            cell = _cell_columns(run_id, run)
            for rows in dataset_rows.values():
                for row in rows:
                    row.update(cell)
            if datasets_out is not None:
                datasets_out.update(dataset_rows)
        sources: dict[str, Any] = {
            "events": event_stream,
            "artifacts": artifact_row_stream,
            "state": state_stream,
            "lineage": lineage_rows,
            **artifact_sources,
        }
        if outcome_plan.get("datasets"):
            sources.update(dataset_rows)
        else:
            # Legacy flat-row packages aggregate over a synthesized event view;
            # keep that behaviour only for pre-dataset packages. The derived
            # rows are bounded by the records they summarise, so they are held;
            # the ledger behind them still streams.
            # Streamed: listing the artifact rows held every artifact's outputs
            # at once -- 342 MB at 40 rounds for an accumulating study.
            derived = self._legacy_derived_rows(event_stream(), artifact_row_stream())
            if derived:
                sources["events"] = lambda: self._with_derived_rows(event_stream(), derived)
        results: list[dict[str, Any]] = []
        # OUT-002: build every plan first, then evaluate them together, so a
        # relation is walked once rather than once per outcome reading it.
        prepared: list[tuple[dict[str, Any], OutcomePlan]] = []
        for definition in definitions:
            join = definition.get("join")
            joined_name: str | None = None
            if isinstance(join, dict):
                left = str(join.get("left", "events"))
                right = str(join.get("right", "artifacts"))
                on = str(join.get("on", "invocation_id"))
                joined_name = _joined_relation_name(left, right, on)
                sources[joined_name] = _hash_join(
                    _source_rows(sources, left), _source_rows(sources, right), on
                )
            aggregation = definition.get("aggregation", {})
            op_type = str(
                aggregation.get(
                    "op", aggregation.get("type", aggregation.get("operation", "count"))
                )
            )
            field = aggregation.get("field") or aggregation.get("select")
            count_rows = not field and op_type == "count"
            if count_rows:
                field = "value"
            if not field:
                continue
            source = definition.get("source", "events")
            source_name = source[0] if isinstance(source, list) and source else source
            if joined_name is not None:
                # When a join is declared it is the evaluation source,
                # regardless of whether the named source also exists.
                source_name = joined_name
            grouping = definition.get("grouping", [])
            if op_type in {"trajectory", "distribution"}:
                operation, agg_op = op_type, "count"
            else:
                operation, agg_op = "aggregate", op_type
            missingness_raw = definition.get("missingness", {})
            missingness = (
                missingness_raw.get("policy", "exclude")
                if isinstance(missingness_raw, dict)
                else str(missingness_raw or "exclude")
            )
            window = definition.get("window")
            window = window if isinstance(window, dict) else None
            plan = OutcomePlan(
                id=definition["id"],
                source=str(source_name),
                select=str(field),
                aggregation=agg_op,
                group_by=tuple(grouping) if grouping else None,
                filters=tuple(definition.get("filters", [])),
                operation=operation,
                missingness=missingness,
                window=window,
                count_rows=count_rows,
            )
            prepared.append((definition, plan))

        evaluations = AnalysisEngine().evaluate_many([plan for _d, plan in prepared], sources)
        for (definition, plan), evaluated in zip(prepared, evaluations, strict=True):
            # The SQL path needs a materialised relation; it is opt-in, so a
            # lazy source is only walked into a list when it is actually on.
            alternate = (
                self._duckdb_outcome_rows(
                    plan, [dict(row) for row in _source_rows(sources, str(plan.source))]
                )
                if os.environ.get("GENESIS_USE_DUCKDB", "0") == "1"
                else None
            )
            if alternate is not None:
                evaluated, engine = alternate
                self.last_outcome_engine = engine
            else:
                self.last_outcome_engine = "python"
            output_schema_ref = definition.get("output_schema")
            if isinstance(output_schema_ref, str) and output_schema_ref in schema_catalog:
                if outcome_catalog is None:
                    raise ValueError(
                        "OUTCOME_SCHEMA_UNAVAILABLE: outcome "
                        f"{definition['id']} declares output_schema "
                        f"'{output_schema_ref}', but this run's build cannot bind a "
                        f"schema catalog: {catalog_error}"
                    )
                for row in evaluated:
                    diagnostics = outcome_catalog.validate(output_schema_ref, row)
                    errors = [
                        f"{diagnostic.instance_pointer or 'root'}: {diagnostic.message}"
                        for diagnostic in diagnostics
                    ]
                    if errors:
                        raise ValueError(
                            "OUTPUT_SCHEMA_VIOLATION: outcome "
                            f"{definition['id']} produced rows failing "
                            f"'{output_schema_ref}': {'; '.join(errors)}"
                        )
            for row in evaluated:
                results.append({"outcome_id": plan.id, **row})
        return results

    @staticmethod
    def _legacy_derived_rows(
        event_rows: Iterable[Mapping[str, Any]], artifact_rows: Iterable[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        """Legacy flat-row synthesis for packages predating declared datasets.

        Retained for backward compatibility only: new packages use the generic
        dataset engine, and the core must not special-case study identifiers.
        """
        derived_rows: list[dict[str, Any]] = []
        seen_analytic: set[tuple[Any, Any]] = set()
        seen_articles: set[str] = set()
        for event in event_rows:
            delta = event.get("state_delta") or {}
            if not isinstance(delta, dict):
                continue
            # A derived row describes its source event; it does not carry the
            # event's whole state delta, which a row reader would count again.
            source = {key: value for key, value in event.items() if key != "state_delta"}
            for record in delta.get("analytics") or []:
                if not isinstance(record, dict):
                    continue
                key = (record.get("user"), record.get("phase"))
                if key in seen_analytic:
                    continue
                seen_analytic.add(key)
                flat = dict(source)
                flat.update(record)
                flat["kind"] = "analytics"
                flat["time"] = event.get("phase", 0)
                flat[_DERIVED_FROM] = event.get("event_id")
                derived_rows.append(flat)
            for record in delta.get("titles") or []:
                if isinstance(record, dict) and record.get("article_id"):
                    if record["article_id"] in seen_articles:
                        continue
                    seen_articles.add(record["article_id"])
                    flat = dict(source)
                    flat["article_count"] = 1
                    flat["kind"] = "publication"
                    flat[_DERIVED_FROM] = event.get("event_id")
                    derived_rows.append(flat)
        seen_detections: set[str] = set()
        for row in artifact_rows:
            if row.get("process_id") != "evaluate-clickbait":
                continue
            artifact_id = str(row.get("artifact_id") or "")
            if artifact_id in seen_detections:
                continue
            seen_detections.add(artifact_id)
            value = row.get("value") or {}
            if isinstance(value, dict) and "detected" in value:
                flat = dict(row)
                flat["detected"] = 1 if value.get("detected") else 0
                flat["kind"] = "measurement"
                derived_rows.append(flat)
        return derived_rows

    @staticmethod
    def _dataset_tables(
        datasets: Mapping[str, list[dict[str, Any]]], build_path: Path
    ) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
        """The datasets as flat tables, and their data dictionary.

        One definition for everything that shows a dataset -- the export files
        and the page -- so a researcher never sees one table on screen and
        another in the file.
        """
        plan = compile_outcome_plan(build_path)
        declared = {str(item.get("id")): item for item in plan.get("datasets") or []}
        schemas_file = build_path / "schemas.json"
        schemas = json.loads(schemas_file.read_text()) if schemas_file.is_file() else {}
        catalog_file = build_path / "artifact_catalog.json"
        catalog = {
            str(entry.get("id")): entry
            for entry in (json.loads(catalog_file.read_text()) if catalog_file.is_file() else [])
            if isinstance(entry, dict)
        }
        tables: dict[str, list[dict[str, Any]]] = {}
        dictionary: dict[str, Any] = {}
        for name in sorted(datasets):
            source = dict((declared.get(name) or {}).get("source") or {})
            raw_rows = list(datasets[name])
            if str(source.get("kind", "")) == "artifacts":
                # An artifact's value is already spread into the row's columns;
                # its nested copy would repeat every field as one JSON cell.
                # A `value` column the dataset's own fields step created is a
                # different thing: it was stripped too, so the column evaluated
                # fine for outcomes but was missing from the exported table and
                # the dictionary.
                declared_fields = {
                    str(step.get("name"))
                    for step in (declared.get(name) or {}).get("fields") or []
                    if isinstance(step, Mapping) and step.get("name")
                }
                # The artifact's nested copy of its payload is a mapping whose
                # fields are already spread into the row, so it repeats them as a
                # single JSON cell. A record's own `value` is kept unless it is
                # such a copy -- including a mapping-valued one, which the earlier
                # rule dropped for every exploded dataset.
                if "value" not in declared_fields:
                    raw_rows = [
                        {
                            k: v
                            for k, v in row.items()
                            if k != "value" or not _value_repeats_row(v, row)
                        }
                        for row in raw_rows
                    ]
            # In run and round order: rows came out in storage order, so round 10
            # sorted before round 2 and a table read out of sequence.
            raw_rows.sort(key=_table_order)
            rows = _parquet_safe(raw_rows)
            columns = sorted({key for row in rows for key in row})
            rows = [{column: row.get(column) for column in columns} for row in rows]
            tables[name] = rows
            artifact = catalog.get(str(source.get("artifact_type") or ""), {})
            schema = schemas.get(str(artifact.get("schema_ref") or ""), {})
            properties = schema.get("properties", {}) if isinstance(schema, dict) else {}
            described: dict[str, Any] = {}
            for column in columns:
                observed = sorted(
                    {type(row[column]).__name__ for row in rows if row.get(column) is not None}
                )
                entry: dict[str, Any] = {"observed_types": observed}
                if column in CELL_COLUMNS or column.startswith("factor_"):
                    entry["origin"] = "engine: the run and cell the row belongs to"
                elif column in properties and isinstance(properties[column], dict):
                    entry["origin"] = f"schema {artifact.get('schema_ref')}"
                    entry["schema"] = properties[column]
                described[column] = entry
            dictionary[name] = {
                "rows": len(rows),
                "source": source,
                "fields": (declared.get(name) or {}).get("fields", []),
                "where": (declared.get(name) or {}).get("where", []),
                "columns": described,
                "origin": _dataset_origin(source, build_path),
            }
        return tables, dictionary

    @staticmethod
    def _write_datasets(
        directory: Path, datasets: Mapping[str, list[dict[str, Any]]], build_path: Path
    ) -> list[Path]:
        """Write each declared dataset as CSV and Parquet, with a data dictionary.

        The datasets are the study's analysis tables. They were built only to
        feed outcomes and never written, so a researcher had to rebuild them from
        the event ledger and artifact payloads.
        """
        directory.mkdir(parents=True, exist_ok=True)
        tables, dictionary = GenesisService._dataset_tables(datasets, build_path)
        written: list[Path] = []
        for name, rows in tables.items():
            # The last line of defence: whatever produced the name, a file lands
            # in this directory or not at all.
            check_dataset_id(name)
            written.append(AnalysisExporter().export_csv(rows, directory / f"{name}.csv"))
            if rows:
                written.append(
                    AnalysisExporter.rows_to_parquet(rows, directory / f"{name}.parquet")
                )
        target = directory / "dictionary.json"
        target.write_text(json.dumps(dictionary, indent=2, sort_keys=True, default=str) + "\n")
        written.append(target)
        return written

    def _import_dataset_tables(self, source_path: Path) -> dict[str, Any]:
        """Keep the dataset tables an exported bundle carries, if it carries any."""
        directory = source_path / "datasets"
        dictionary_path = directory / "dictionary.json"
        if not dictionary_path.is_file():
            return {}
        dictionary = json.loads(dictionary_path.read_text())
        if not isinstance(dictionary, dict):
            raise ValueError("IMPORT_RUN: datasets/dictionary.json must be an object")
        tables: dict[str, str] = {}
        for name in dictionary:
            dataset_id = check_dataset_id(name)
            parquet = directory / f"{dataset_id}.parquet"
            csv_path = directory / f"{dataset_id}.csv"
            if parquet.is_file():
                import pyarrow.parquet as pq

                try:
                    rows = pq.read_table(parquet).to_pylist()
                except Exception as exc:
                    raise ValueError(
                        f"IMPORT_RUN: dataset '{dataset_id}' could not be read"
                    ) from exc
            elif csv_path.is_file():
                import csv

                with csv_path.open(newline="") as handle:
                    rows = list(csv.DictReader(handle))
            else:
                # A dictionary entry with no table is a bundle claiming a dataset
                # it does not carry: served as an empty table it reads as a
                # dataset that happened to have no rows.
                raise ValueError(
                    f"IMPORT_RUN: dataset '{dataset_id}' is listed in the dictionary but "
                    "carries no table"
                )
            ref = self.persistence.object_store.put(
                json.dumps(rows, sort_keys=True, default=str).encode(), "application/json"
            )
            tables[dataset_id] = ref.digest
        dictionary_ref = self.persistence.object_store.put(
            json.dumps(dictionary, sort_keys=True).encode(), "application/json"
        )
        return {"imported_datasets": {"tables": tables, "dictionary": dictionary_ref.digest}}

    def _load_imported_dataset_tables(
        self, imported: Mapping[str, Any]
    ) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
        root = self.persistence.object_store.root.resolve()

        def load(digest: str) -> Any:
            if not isinstance(digest, str) or not _CONTENT_DIGEST.fullmatch(digest):
                raise ValueError(
                    "DATASET_DIGEST: an imported dataset reference must be a content digest"
                )
            path = (root / digest[:2] / digest[2:]).resolve()
            if path != root and root not in path.parents:
                raise ValueError(
                    "DATASET_DIGEST: an imported dataset reference escapes the object store"
                )
            return json.loads(path.read_bytes())

        tables = {
            str(name): list(load(str(digest)))
            for name, digest in dict(imported.get("tables") or {}).items()
        }
        dictionary = load(str(imported["dictionary"])) if imported.get("dictionary") else {}
        return tables, dict(dictionary)

    def run_datasets(
        self, run_id: str, *, analysis_build: str | Path | None = None
    ) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
        """A run's datasets as the tables its export would write, and their dictionary."""
        run = self.get_run(run_id)
        imported = run.get("imported_datasets")
        if isinstance(imported, Mapping):
            if analysis_build is not None:
                # The bundle's tables are the run's evidence; an analysis build
                # cannot rebuild them, and skipping this branch answered with an
                # empty dataset set instead of saying so.
                raise ValueError(
                    f"DATASETS_UNAVAILABLE: run '{run_id}' was imported, so its tables come "
                    "from its bundle; an analysis build does not apply to it"
                )
            # An imported run's tables are the ones its bundle carried; it may
            # have no build to rebuild them from.
            return self._load_imported_dataset_tables(imported)
        build_ref = run.get("build") or run.get("build_path")
        if not build_ref:
            raise ValueError(
                f"DATASETS_UNAVAILABLE: run '{run_id}' has no build to define its datasets"
            )
        build_path = self.resolve_path(str(build_ref))
        if analysis_build is not None:
            build_path = self._analysis_build(build_path, analysis_build)
        # Paging a dataset asked for every table again: each page re-evaluated
        # every outcome and rebuilt every table, so an M-page dataset cost M
        # full rebuilds. The result depends only on the run's evidence and the
        # build read, so it is kept until either changes -- a commit landing
        # changes the event marker even while the run's version does not.
        manifest = build_path / "build_manifest.json"
        key = (
            run_id,
            str(build_path),
            # The build's content, not only its path: a build deleted and
            # recompiled in place served the old build's tables.
            hashlib.sha256(manifest.read_bytes()).hexdigest() if manifest.is_file() else "",
            str(run.get("status")),
            int(run.get("version") or 0),
            self.persistence.event_marker(run_id),
        )
        cached = self._dataset_table_cache.get(key)
        if cached is not None:
            self._dataset_table_cache.move_to_end(key)
            return cached
        datasets: dict[str, list[dict[str, Any]]] = {}
        self.evaluate_outcomes(run_id, datasets_out=datasets, analysis_build=analysis_build)
        if self._retention_purges_raw(json.loads((build_path / "processes.json").read_text())):
            datasets = {
                name: GenesisService._redact_raw_responses(rows) for name, rows in datasets.items()
            }
        result = self._dataset_tables(datasets, build_path)
        self._dataset_table_cache[key] = result
        while len(self._dataset_table_cache) > _DATASET_TABLE_CACHE_LIMIT:
            self._dataset_table_cache.popitem(last=False)
        return result

    @staticmethod
    def _with_derived_rows(
        events: Iterable[Mapping[str, Any]], derived: list[dict[str, Any]]
    ) -> Iterator[Mapping[str, Any]]:
        """Raw events with each derived row placed after the evidence it summarises.

        The derived rows were all put before the first raw event, so an ordered
        or windowed reading of the stream saw every summary out of place. A row
        derived from an event follows that event; one derived from an artifact
        follows the last event of its round.
        """
        by_event: dict[Any, list[dict[str, Any]]] = {}
        by_phase: dict[Any, list[dict[str, Any]]] = {}
        for row in derived:
            row = dict(row)
            source = row.pop(_DERIVED_FROM, None)
            if source is not None:
                by_event.setdefault(source, []).append(row)
            else:
                by_phase.setdefault(row.get("phase"), []).append(row)
        current_phase: Any = None
        for event in events:
            phase = event.get("phase")
            if current_phase is not None and phase != current_phase:
                yield from by_phase.pop(current_phase, [])
            current_phase = phase
            yield event
            yield from by_event.pop(event.get("event_id"), [])
        if current_phase is not None:
            yield from by_phase.pop(current_phase, [])
        for rows in (*by_event.values(), *by_phase.values()):
            yield from rows

    @staticmethod
    def _retention_purges_raw(processes: list[Mapping[str, Any]]) -> bool:
        return bool(GenesisService._purging_processes(processes))

    def _export_retention(self, run: Mapping[str, Any], processes: list[Mapping[str, Any]]) -> str:
        """How this bundle treats raw provider bodies.

        The label used to be read only from the build's processes, so a re-export
        of a run whose source had already removed them claimed ``retain_raw_responses``.
        """
        if run.get("retention_policy") == "purge_raw_responses" or self._retention_purges_raw(
            processes
        ):
            return "purge_raw_responses"
        marker = "<purged-by-retention>"
        for event in self.persistence.iter_events(str(run["id"])):
            if _event_has_purge_marker(event, marker):
                return "purge_raw_responses"
        return "retain_raw_responses"

    def _write_imported_datasets(self, directory: Path, imported: Mapping[str, Any]) -> list[Path]:
        """Write the tables an imported run already carries."""
        tables, dictionary = self._load_imported_dataset_tables(imported)
        if not tables and not dictionary:
            return []
        directory.mkdir(parents=True, exist_ok=True)
        written: list[Path] = []
        for name, rows in tables.items():
            dataset_id = check_dataset_id(name)
            written.append(AnalysisExporter().export_csv(rows, directory / f"{dataset_id}.csv"))
            if rows:
                written.append(
                    AnalysisExporter.rows_to_parquet(rows, directory / f"{dataset_id}.parquet")
                )
        target = directory / "dictionary.json"
        target.write_text(json.dumps(dictionary, indent=2, sort_keys=True, default=str) + "\n")
        written.append(target)
        return written

    @staticmethod
    def _purging_processes(processes: list[Mapping[str, Any]]) -> set[str]:
        """Ids of processes whose trace policy declares a raw-response purge."""
        purging: set[str] = set()
        for process in processes:
            trace = process.get("trace_policy", {})
            retention = trace.get("retention") if isinstance(trace, Mapping) else None
            # An exact value, never a substring: "never-purge" purged.
            if retention_purges(retention):
                purging.add(str(process.get("id")))
        return purging

    @staticmethod
    def _redact_raw_responses(value: Any) -> Any:
        """Replace raw provider bodies with a purge marker (AW-20); outputs remain."""
        return _redact_raw_responses(value)[0]

    def _elicitation_provider(self, profile_id: str, *, draft: bool = False) -> Any:
        profile = self._full_model_profile(profile_id)
        if profile.get("provider") == "answer-pool":
            raise ValueError(
                f"MODEL_PROFILE: answer-pool profile '{profile_id}' cannot act as the "
                "assistant; choose an openai-compatible profile"
            )
        configured = profile.get("parameters")
        # Only a format GENESIS adds may be downgraded on a 400. An explicit
        # response_format is the profile's own setting, so the provider is told
        # about neither the added key nor a fallback for it.
        adds_format = not (isinstance(configured, Mapping) and "response_format" in configured)
        # The evaluation call adds a json_schema, so a 400 can fall back to
        # json_object. The draft call already adds json_object: there is no
        # weaker format to send, and re-sending the same body is not a retry
        # (issue #115 criterion 6), so a 400 is surfaced instead.
        add_fallback = adds_format and not draft
        return OpenAICompatibleProvider(
            base_url=str(profile["base_url"]),
            model=str(profile["model"]),
            api_key_env=str(profile.get("api_key_env") or "OPENAI_API_KEY"),
            api_key=profile.get("api_key"),
            timeout=float(profile.get("timeout", 60)),
            max_retries=int(profile.get("max_retries", DEFAULT_MAX_RETRIES)),
            **cast(
                dict[str, Any],
                (
                    {
                        "added_parameters": {"response_format"},
                        "parameter_fallbacks": {"response_format": {"type": "json_object"}},
                    }
                    if add_fallback
                    else {}
                ),
            ),
        )

    def _load_stored_package(self, specification_id: str) -> dict[str, Any] | None:
        """The stored canonical package, or None when it cannot be read.

        A request is not the place to refuse a package: a missing, partial or
        invalid stored package gives the "none" form of the theory sections and
        leaves the upstream projections empty, as they were before any stage
        was approved.
        """
        from genesis.compiler import StudyCompiler

        directory = self._specification_dir(specification_id)
        if not (directory / "metadata.json").is_file():
            return None
        try:
            return StudyCompiler(directory, stored=True)._load()
        except Exception:  # noqa: BLE001 - an unreadable package must not fail a request
            return None

    def _declared_theory_inputs(self, session: Any) -> tuple[dict[str, list[str]], set[str]]:
        """The edges openness declares and the mechanism ids the domain declares."""
        from genesis.compiler import read_declared_theory_inputs

        loaded = self._load_stored_package(session.specification_id)
        if loaded is None:
            return {}, set()
        return read_declared_theory_inputs(loaded)

    def _approved_upstream_projections(self, session: Any) -> dict[str, str]:
        loaded = self._load_stored_package(session.specification_id)
        if loaded is None:
            return {}
        canonical = {
            name: model.model_dump(mode="json") if hasattr(model, "model_dump") else model
            for name, model in loaded.items()
        }
        workflow = self._elicitation_engine.workflow_for(session)
        projections: dict[str, str] = {}
        for stage in workflow.stages:
            if stage.id == session.current_stage:
                break
            progress = session.stages.get(stage.id)
            if progress is None or progress.status != "approved":
                continue
            for owned in stage.owned_paths:
                section = owned.strip("/") or ""
                parts = [part for part in section.split("/") if part]
                if not parts:
                    continue
                value: Any = canonical
                found = True
                for part in parts:
                    if isinstance(value, Mapping) and part in value:
                        value = value[part]
                    elif isinstance(value, list) and part.removeprefix("-").isdigit():
                        index = int(part)
                        if not -len(value) <= index < len(value):
                            found = False
                            break
                        value = value[index]
                    else:
                        found = False
                        break
                if not found:
                    continue
                # The whole-section projections shown today are mappings; a
                # nested owned path such as /protocol/factors may be any
                # canonical value, and a list (even an empty one) is shown too.
                if len(parts) == 1 and not isinstance(value, dict):
                    continue
                projections[section] = yaml.safe_dump(value, sort_keys=False)
        return projections

    def _checklist_state(self, specification_id: str) -> dict[str, Any]:
        try:
            checklist = self.get_checklist(specification_id)["items"]
        except KeyError:
            return {}
        return {item["id"]: item for item in checklist}

    def start_elicitation(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        specification_id = str(payload.get("specification_id", ""))
        workflow_id = str(payload.get("workflow_id", "three-layer-study"))
        model_profile_id = str(payload.get("model_profile_id", ""))
        researcher_id = str(payload.get("researcher_id", "researcher"))
        if not specification_id or not model_profile_id:
            raise ValueError("VALIDATION_ERROR: specification_id and model_profile_id are required")
        mode = payload.get("mode", "guided")
        if mode not in {"guided", "agent"}:
            raise ValueError("VALIDATION_ERROR: mode must be 'guided' or 'agent'")
        agent_id: str | None = None
        if mode == "agent":
            raw_agent_id = payload.get("agent_id")
            if not isinstance(raw_agent_id, str) or not raw_agent_id.strip():
                raise ValueError(
                    "VALIDATION_ERROR: agent_id is required and must be non-blank "
                    "for an agent session"
                )
            if raw_agent_id in {researcher_id, "assistant", model_profile_id}:
                raise ValueError(
                    "VALIDATION_ERROR: agent_id must differ from researcher_id, "
                    "'assistant' and model_profile_id"
                )
            agent_id = raw_agent_id
        try:
            self.get_model_profile(model_profile_id)
        except KeyError as exc:
            raise ValueError(
                f"PROFILE_NOT_FOUND: unknown model profile '{model_profile_id}'"
            ) from exc
        created_session_id: str | None = None
        session: Any = None
        try:
            base_version = int(
                payload.get(
                    "base_specification_version",
                    self.get_specification(specification_id)["version"],
                )
            )
        except KeyError:
            # A missing specification starts as a minimal canonical draft so the
            # browser flow can preview and approve the first stage immediately.
            # The session is started inside that same transaction: if the engine
            # refuses, the specification this call created is rolled back, so no
            # record can name a session that never created it.
            created_session_id = str(payload.get("session_id") or uuid.uuid4())
            try:
                with self._package_transaction(specification_id):
                    self._create_specification(
                        {
                            "id": specification_id,
                            "title": specification_id,
                            "description": ("Initialized by the interactive elicitation session."),
                        },
                        provenance={
                            "origin": "elicitation",
                            "sessions": [created_session_id],
                        },
                    )
                    session = self._elicitation_engine.start_session(
                        specification_id=specification_id,
                        workflow_id=workflow_id,
                        model_profile_id=model_profile_id,
                        researcher_id=researcher_id,
                        base_specification_version=1,
                        session_id=created_session_id,
                        mode=mode,
                        agent_id=agent_id,
                    )
                base_version = 1
            except ValueError as exc:
                if not str(exc).startswith("ALREADY_EXISTS"):
                    raise
                # The directory exists without a readable metadata.json (a
                # half-deleted or cleared package). It is not a specification to
                # refuse the session for: start at version 1 and let the
                # request builders show the empty package they find.
                created_session_id = None
                try:
                    base_version = int(self.get_specification(specification_id)["version"])
                except KeyError:
                    base_version = 1
        if session is None:
            session = self._elicitation_engine.start_session(
                specification_id=specification_id,
                workflow_id=workflow_id,
                model_profile_id=model_profile_id,
                researcher_id=researcher_id,
                base_specification_version=base_version,
                session_id=(str(payload["session_id"]) if payload.get("session_id") else None),
                mode=mode,
                agent_id=agent_id,
            )
        return self.get_elicitation(session.session_id)

    def get_elicitation(self, session_id: str) -> dict[str, Any]:
        session = self._elicitation_engine.require_session(session_id)
        workflow, stage = self._elicitation_engine.stage_for(session)
        allowed_actions = self._allowed_elicitation_actions(session)
        view = {
            "session_id": session.session_id,
            "specification_id": session.specification_id,
            "workflow_id": session.workflow_id,
            "workflow_version": session.workflow_version,
            "model_profile_id": session.model_profile_id,
            "researcher_id": session.researcher_id,
            "mode": session.mode,
            "agent_id": session.agent_id,
            "mode_changes": [dict(change) for change in session.mode_changes],
            "current_stage": session.current_stage,
            "status": session.status,
            "base_specification_version": session.base_specification_version,
            "current_question": session.current_question,
            "current_suggestions": [
                {"label": label, "value": value} for label, value in session.current_suggestions
            ],
            "clarification": self._clarification_projection(session, stage),
            "stages": {
                stage_id: progress.model_dump() for stage_id, progress in session.stages.items()
            },
            "turns": [
                {
                    "id": turn.id,
                    "stage_id": turn.stage_id,
                    "question": turn.question,
                    "answer": turn.answer,
                    "response_mode": turn.response_mode,
                    "provider": turn.provider,
                    "model": turn.model,
                    "recorded_by": turn.recorded_by,
                    "created_at": turn.created_at,
                }
                for turn in session.turns
            ],
            "invalidations": session.invalidations,
            "pending_preview": session.pending_preview,
            "pending_proposed_by": session.pending_proposed_by,
            "last_assistant_attempts": list(session.last_assistant_attempts),
            "allowed_actions": allowed_actions,
            "editable_sections": self._editable_elicitation_sections(session, stage),
        }
        return view

    def _editable_elicitation_sections(self, session: Any, stage: Any) -> dict[str, str]:
        """The accepted YAML of the sections this stage may edit.

        The portal has no preview to fill the editor from when no draft is
        pending (for example after a failed draft), so the session view carries
        the accepted package's own text for each owned canonical section. A
        section the package does not hold yet maps to empty text.
        """
        from genesis.compiler import CANONICAL

        directory = self._specification_dir(session.specification_id)
        accepted = {path.name: path.read_text() for path in sorted(directory.glob("*.yaml"))}
        sections: dict[str, str] = {}
        for owned in stage.owned_paths:
            section = owned.strip("/") or ""
            if section not in CANONICAL:
                continue
            filename = section + ".yaml"
            sections[filename] = accepted.get(filename, "")
        return sections

    @staticmethod
    def _clarification_projection(session: Any, stage: Any) -> dict[str, Any]:
        progress = session.stages[stage.id]
        required = [decision for decision in stage.critical_decisions if decision.required]
        remaining = [
            decision.id
            for decision in required
            if progress.decision_coverage.get(decision.id, "unresolved")
            not in {"covered", "defaulted"}
        ]
        covered = len(required) - len(remaining)
        return {
            "turns_used": progress.turn_count,
            "turns_remaining": max(0, stage.clarification.max_turns - progress.turn_count),
            "max_turns": stage.clarification.max_turns,
            "limit_reached": progress.limit_reached,
            "deferred_questions": list(progress.deferred_questions),
            "required_decisions": len(required),
            "covered_decisions": covered,
            "remaining_decisions": remaining,
        }

    def record_elicitation_statement(
        self,
        session_id: str,
        statement: str,
        *,
        recorded_by: str,
        question: str | None = None,
    ) -> dict[str, Any]:
        """Record a researcher statement the agent heard, as a turn, with no model call.

        Only an agent session accepts one, and only from its agent. The turn is
        the whole write: no model call, no decision coverage and no change to
        the specification, so the agent cannot advance the guided clarification
        loop by restating what the researcher said.
        """
        session = self._elicitation_engine.require_session(session_id)
        # Resolve the recorded version before the action's own checks, as every
        # other action does, so a version the registry no longer holds is
        # refused as such and nothing is written.
        self._elicitation_engine.stage_for(session)
        if session.mode != "agent" or session.status not in {
            "awaiting_answer",
            "awaiting_approval",
        }:
            raise ValueError(
                f"ELICITATION_STATE_CONFLICT: session is {session.status} in "
                f"{session.mode} mode, so it records no agent statement"
            )
        if not isinstance(recorded_by, str) or recorded_by != session.agent_id:
            raise ValueError(
                "VALIDATION_ERROR: recorded_by must be the session's agent_id for an "
                "agent statement"
            )
        if not isinstance(statement, str) or not statement.strip():
            raise ValueError("VALIDATION_ERROR: statement must be non-empty text")
        self._elicitation_engine.record_agent_statement(
            session_id,
            answer=statement,
            recorded_by=recorded_by,
            question=question,
        )
        return self.get_elicitation(session_id)

    def propose_elicitation_edit(
        self,
        session_id: str,
        proposal: Mapping[str, Any],
        *,
        proposed_by: str,
    ) -> dict[str, Any]:
        """Store an agent's stage proposal and preview it against the pinned base.

        The proposal is the same ``SpecificationPatch`` a guided draft uses, so
        it passes the same checks. It becomes the pending patch in one store
        update, with the agent recorded as its proposer and any earlier preview
        cleared; the preview then runs the existing path, intent check included.
        Nothing here writes the specification: only the researcher's approval
        of the stage does.
        """
        session = self._elicitation_engine.require_session(session_id)
        workflow, stage = self._elicitation_engine.stage_for(session)
        if session.mode != "agent" or session.status in {"completed", "cancelled"}:
            raise ValueError(
                f"ELICITATION_STATE_CONFLICT: session is {session.status} in "
                f"{session.mode} mode, so it accepts no agent proposal"
            )
        if not isinstance(proposed_by, str) or proposed_by != session.agent_id:
            raise ValueError(
                "VALIDATION_ERROR: proposed_by must be the session's agent_id for an agent proposal"
            )
        try:
            patch = ElicitationSpecificationPatch.model_validate(proposal)
        except ValidationError as exc:
            raise ValueError(f"ASSISTANT_OUTPUT_INVALID: {exc}") from exc
        if not patch.operations:
            raise ValueError("VALIDATION_ERROR: a proposal needs at least one operation")
        if patch.stage_id != session.current_stage:
            raise ValueError(
                "ASSISTANT_OUTPUT_INVALID: a proposal must target the session's current stage"
            )
        patch.validate_base_version(session.base_specification_version)
        code_patch = tuple(
            operation for operation in patch.operations if is_code_path(str(operation.path))
        )
        canonical_patch = tuple(
            operation for operation in patch.operations if not is_code_path(str(operation.path))
        )
        patch.model_copy(update={"operations": canonical_patch}).validate_owned_paths(
            stage.owned_paths
        )
        self._patch_preview.validate_code_operations(
            code_patch,
            stage=stage,
            live_directory=self._specification_dir(session.specification_id),
        )
        current_form = self._current_form_payload(
            self._specification_dir(session.specification_id), session.specification_id
        )
        current_canonical = self._canonical_specification(current_form)
        current_canonical["schemas"] = current_form.get("schemas", {})
        current_canonical["prompts"] = current_form.get("prompts", {})
        validate_protected_paths(
            workflow,
            stage,
            current_canonical,
            apply_operations(current_canonical, canonical_patch),
        )
        patch.validate_turn_references(session.turn_ids)
        patch.validate_evidence()
        patch.validate_checklist_items(stage.checklist_items)

        def _mutate(stored: Any) -> None:
            stored.pending_patch = patch.model_dump(mode="json")
            stored.pending_preview = None
            stored.pending_proposed_by = session.agent_id
            progress = stored.stages[stored.current_stage]
            # A stage a reopen marked stays marked; any other one is put in
            # review exactly as a researcher's edit puts it.
            if progress.status != "needs_review":
                progress.status = "awaiting_approval"
            progress.review_mode = True
            stored.status = "awaiting_approval"

        self._elicitation_store.update(session_id, _mutate)
        return self.preview_elicitation_stage(session_id)

    def change_elicitation_mode(
        self,
        session_id: str,
        mode: str,
        *,
        requested_by: str,
        agent_id: str | None = None,
    ) -> dict[str, Any]:
        """Change an open session's mode in either direction, recording it.

        Only the session's researcher may change it. A change writes the
        session's ``mode``, ``agent_id`` and one ``mode_changes`` entry, and
        clears ``pending_preview`` because the preview was computed under the
        other mode's checks. The pending patch and its proposer are kept, so
        the guided draft that was refused remains and the agent's proposal
        replaces it in the usual way. Nothing else is written: no model call,
        no specification, no ``code/`` and no package version.
        """
        session = self._elicitation_engine.require_session(session_id)
        # Resolve the recorded version before the action's own checks, as every
        # other action does, so a version the registry no longer holds is
        # refused as such and nothing is written.
        self._elicitation_engine.stage_for(session)
        if not isinstance(mode, str) or mode not in {"guided", "agent"}:
            raise ValueError("VALIDATION_ERROR: mode must be 'guided' or 'agent'")
        if not isinstance(requested_by, str) or requested_by != session.researcher_id:
            raise ValueError("VALIDATION_ERROR: requested_by must be the session's researcher_id")
        if session.status in {"completed", "cancelled"}:
            raise ValueError(
                f"ELICITATION_STATE_CONFLICT: session is {session.status}, so its "
                "mode cannot change"
            )
        if mode == session.mode:
            raise ValueError(f"ELICITATION_STATE_CONFLICT: session is already in {mode} mode")
        entering_agent_id: str | None = None
        if mode == "agent":
            # The same validation, and the same messages, as start_elicitation.
            if not isinstance(agent_id, str) or not agent_id.strip():
                raise ValueError(
                    "VALIDATION_ERROR: agent_id is required and must be non-blank "
                    "for an agent session"
                )
            if agent_id in {session.researcher_id, "assistant", session.model_profile_id}:
                raise ValueError(
                    "VALIDATION_ERROR: agent_id must differ from researcher_id, "
                    "'assistant' and model_profile_id"
                )
            entering_agent_id = agent_id
        entry = {
            "from": session.mode,
            "to": mode,
            # The agent entering agent mode, or the one leaving it.
            "agent_id": entering_agent_id if mode == "agent" else session.agent_id,
            "requested_by": requested_by,
            "stage_id": session.current_stage,
            "at": datetime.now(UTC).isoformat(),
        }

        def _mutate(stored: Any) -> None:
            stored.mode = mode
            stored.agent_id = entering_agent_id
            stored.pending_preview = None
            stored.mode_changes = [*stored.mode_changes, entry]

        # One store update: a failure inside it leaves the stored session as it
        # was, and the change can be retried.
        self._elicitation_store.update(session_id, _mutate)
        return self.get_elicitation(session_id)

    def _allowed_elicitation_actions(self, session: Any) -> list[str]:
        if session.status == "cancelled":
            return []
        if session.status == "completed":
            return ["reopen_stage"]
        progress = session.stages[session.current_stage]
        actions: list[str] = []
        if session.status == "awaiting_answer":
            actions.append("submit_message")
            if progress.status == "needs_review":
                # A stage a reopen marked is edited from its accepted sections,
                # and an approved-before stage can be re-approved as it stands.
                # A never-approved stage has no reviewed draft to re-approve, so
                # its approval waits for the reviewed patch an edit leaves. The
                # readiness gate offered here is the one edit and approval read.
                _, stage = self._elicitation_engine.stage_for(session)
                if self._draft_readiness_refusal(session, stage, allow_needs_review=True) is None:
                    actions.append("edit_draft")
                if session.pending_patch is not None or self._stage_was_approved(
                    session, session.current_stage
                ):
                    actions.append("approve")
        elif session.status == "awaiting_approval":
            _, stage = self._elicitation_engine.stage_for(session)
            if progress.status == "needs_review":
                if self._draft_readiness_refusal(session, stage, allow_needs_review=True) is None:
                    actions.append("edit_draft")
                if session.pending_patch is not None or self._stage_was_approved(
                    session, session.current_stage
                ):
                    actions.append("approve")
            elif progress.status == "draft_ready":
                actions.append("draft")
                if not progress.review_mode:
                    # No draft is pending (an attempt may have failed), but the
                    # stage is ready to draft, so its YAML can be edited from the
                    # accepted package. The same readiness gate decides both.
                    if self._draft_readiness_refusal(session, stage) is None:
                        actions.append("edit_draft")
            elif session.pending_preview is None:
                actions.append("preview")
            else:
                actions.append("approve")
            actions.append("revise")
            if progress.review_mode and progress.status != "needs_review":
                actions.extend(["submit_message", "draft", "edit_draft"])
        if any(item.status == "approved" for item in session.stages.values()):
            actions.append("reopen_stage")
        actions.append("cancel")
        return actions

    def execute_elicitation_mutation(
        self,
        session_id: str,
        *,
        operation: str,
        payload: Mapping[str, Any],
        expected_version: Any,
        idempotency_key: str | None,
        mutation: Callable[[], dict[str, Any]],
    ) -> dict[str, Any]:
        material = json.dumps(
            {"operation": operation, "payload": dict(payload)},
            sort_keys=True,
            separators=(",", ":"),
            default=str,
        )
        payload_hash = hashlib.sha256(material.encode()).hexdigest()

        def _execute() -> dict[str, Any]:
            self._require_expected_version(session_id, expected_version)
            return mutation()

        # The recorded version is checked before the idempotency cache: a cached
        # reply would report an action under a workflow the service can no longer
        # serve. Cancel reads no definition and stays the way to discard such a
        # session, so it is the one operation exempt from the check.
        if operation != "cancel":
            session = self._elicitation_engine.require_session(session_id)
            self._elicitation_engine.workflow_for(session)
        return self._elicitation_store.run_idempotent(
            session_id, idempotency_key, payload_hash, _execute
        )

    def submit_elicitation_message(
        self,
        session_id: str,
        answer: str,
        *,
        response_mode: str = "free_form",
        suggestion_index: int | None = None,
    ) -> dict[str, Any]:
        session = self._elicitation_engine.require_session(session_id)
        # The recorded version is resolved before the action's own checks: a
        # version that is no longer held is refused as such, before any write.
        workflow, stage = self._elicitation_engine.stage_for(session)
        if session.status not in {"awaiting_answer", "awaiting_approval"}:
            raise ValueError(
                f"ELICITATION_STATE_CONFLICT: session is {session.status}, not awaiting_answer"
            )
        if not isinstance(answer, str) or not answer.strip():
            raise ValueError("VALIDATION_ERROR: answer must be non-empty text")
        clarification = self._clarification_projection(session, stage)
        progress = session.stages[stage.id]
        if (
            progress.review_mode
            or session.status == "awaiting_approval"
            or (progress.turn_count + 1 >= stage.clarification.max_turns)
        ):
            before = session.model_copy(deep=True)
            self._elicitation_engine.record_researcher_answer(
                session, answer=answer, response_mode="free_form"
            )
            progress.review_mode = True
            progress.limit_reached = progress.turn_count >= stage.clarification.max_turns
            self._elicitation_engine.transition(
                session,
                "awaiting_approval",
                stage_status="draft_ready",
                question="Review the draft, edit it, or send feedback. Approve when ready.",
                suggestions=(),
            )
            self._elicitation_store.put_pending_preview(session_id, None)
            try:
                self.draft_elicitation(session_id)
                return self.preview_elicitation_stage(session_id)
            except Exception:
                # The answer is rolled back; what the failed draft recorded is not.
                attempts = self._elicitation_store.get(session_id).last_assistant_attempts
                before.last_assistant_attempts = attempts
                self._elicitation_store.update(
                    session_id, lambda stored: stored.__dict__.update(before.__dict__)
                )
                raise
        suggestions = session.current_suggestions
        effective_answer = answer
        effective_mode = response_mode
        if suggestion_index is not None and 0 <= int(suggestion_index) < len(suggestions):
            label, value = suggestions[int(suggestion_index)]
            effective_mode = "suggested" if answer == value else "edited"
        provider_name, provider = self._provider_fail_safe(
            self._elicitation_provider, session.model_profile_id
        )
        theory_declarations = (
            self._declared_theory_inputs(session) if "/theory" in stage.owned_paths else None
        )
        request = self._elicitation_assistant.assemble_evaluation_request(
            workflow,
            stage,
            session,
            projections=self._approved_upstream_projections(session),
            checklist_state=self._checklist_state(session.specification_id),
            pending_answer=effective_answer,
            clarification_state={
                **clarification,
                "decision_coverage": dict(session.stages[stage.id].decision_coverage),
            },
            response_schema=workflow.response_schema("assistant-evaluation.schema.json"),
            theory_declarations=theory_declarations,
        )
        pending_turn_id = len(session.turns) + 1
        stage_turn_ids = {turn.id for turn in session.turns if turn.stage_id == stage.id} | {
            pending_turn_id
        }
        # The model may number this stage's rendered "Conversation turns" from 1;
        # map stage-local ids (1..k) onto the stage's global ids.
        stage_globals = sorted(turn.id for turn in session.turns if turn.stage_id == stage.id)
        # the pending (not-yet-recorded) turn is the stage's next local index
        stage_globals = [*stage_globals, pending_turn_id]
        local_map = {index: global_id for index, global_id in enumerate(stage_globals, 1)}
        profile = self.get_model_profile(session.model_profile_id)

        def _validate_evaluation(text: str) -> Any:
            evaluation = self._elicitation_assistant.parse_evaluation(
                text,
                stage_turn_ids,
                local_map,
                response_schema=workflow.response_schema("assistant-evaluation.schema.json"),
            )
            evaluation.validate_decisions(stage, stage_turn_ids, local_map)
            if evaluation.status == "needs_clarification":
                proposed_question = evaluation.next_question or (
                    evaluation.ambiguities[0].question if evaluation.ambiguities else ""
                )
                if proposed_question in set(session.stages[stage.id].asked_questions):
                    raise ValueError(
                        "ASSISTANT_DECISION_INVALID: this question was already asked; "
                        "ask something new"
                    )
            return evaluation

        try:
            evaluation, response, attempts = self._generate_validated_elicitation_output(
                provider=provider,
                profile=profile,
                prompt=request,
                schema=workflow.response_schema("assistant-evaluation.schema.json"),
                response_model=AssistantEvaluation,
                validator=_validate_evaluation,
            )
        except _ElicitationOutputFailure as exc:
            self._elicitation_store.put_assistant_attempts(session.session_id, exc.attempts)
            raise ValueError(str(exc)) from exc
        session.last_assistant_attempts = attempts
        # Recording the answer spans several saves. If any later step fails, the
        # session is restored, so a retry records the answer once instead of
        # leaving a phantom turn and then adding a second (M17).
        before = session.model_copy(deep=True)
        try:
            turn = self._elicitation_engine.record_researcher_answer(
                session,
                answer=effective_answer,
                response_mode=effective_mode,  # type: ignore[arg-type]
                question=session.current_question,
                suggestions=suggestions,
            )
            self._elicitation_store.set_answer_metadata(
                session.session_id, turn.id, provider_name, getattr(response, "model", None)
            )
            self._elicitation_store.put_turn_evaluation(session.session_id, turn.id, evaluation)
            session = self._merge_decision_coverage(session.session_id, stage, evaluation)
            remaining = self._remaining_required_decisions(session, stage)
            if not remaining:
                self._elicitation_engine.transition(
                    session, "awaiting_approval", stage_status="draft_ready"
                )
                return self.get_elicitation(session_id)

            if evaluation.status == "needs_clarification":
                question = evaluation.next_question or evaluation.ambiguities[0].question
                next_suggestions = evaluation.next_suggestions or (
                    evaluation.ambiguities[0].suggestions if evaluation.ambiguities else ()
                )
                self._elicitation_engine.transition(
                    session,
                    "awaiting_answer",
                    stage_status="clarifying",
                    question=question,
                    suggestions=tuple((s.label, s.value) for s in next_suggestions),
                )
                self._elicitation_store.append_asked_question(
                    session.session_id, stage.id, question
                )
                return self.get_elicitation(session_id)
            raise ValueError(
                "ASSISTANT_DECISION_INVALID: assistant reported readiness while required "
                "decisions remain unresolved: " + ", ".join(remaining)
            )

        except Exception:
            self._elicitation_store.update(
                session_id, lambda stored: stored.__dict__.update(before.__dict__)
            )
            raise

    def _merge_decision_coverage(self, session_id: str, stage: Any, evaluation: Any) -> Any:
        def _mutate(stored: Any) -> None:
            progress = stored.stages[stage.id]
            for item in evaluation.decision_coverage:
                previous = progress.decision_coverage.get(item.decision_id, "unresolved")
                if previous in {"covered", "defaulted"} and item.status == "unresolved":
                    continue
                progress.decision_coverage[item.decision_id] = item.status

        return self._elicitation_store.update(session_id, _mutate)

    @staticmethod
    def _remaining_required_decisions(session: Any, stage: Any) -> list[str]:
        progress = session.stages[stage.id]
        return [
            decision.id
            for decision in stage.critical_decisions
            if decision.required
            and progress.decision_coverage.get(decision.id, "unresolved")
            not in {"covered", "defaulted"}
        ]

    def _stage_was_approved(self, session: Any, stage_id: str) -> bool:
        """Whether the accepted package already carries this stage's approval."""
        try:
            current = self.get_specification(session.specification_id)
        except KeyError:
            return False
        return any(
            approval.get("stage") == stage_id
            for approval in current.get("elicitation_approvals", [])
        )

    def _draft_readiness_refusal(
        self, session: Any, stage: Any, *, allow_needs_review: bool = False
    ) -> str | None:
        """The refusal ``draft_elicitation``, an edit and an approval share.

        A draft request and an edit from the accepted package both start when the
        stage is ready to draft. Checking it here keeps the two in one place, so
        an edit can never approve a stage a draft request would have refused.

        A stage a reopen marked ``needs_review`` is ready in the same sense: it
        was approved before, so its accepted sections are the draft, or it was
        never approved, in which case its required decisions must be covered
        just as a draft request requires before an edit can start one. Only the
        review paths pass ``allow_needs_review``; a draft request keeps its own
        refusal, since drafting a marked stage would make a provider call the
        base refused and replace the marker before approval.
        """
        progress = session.stages[session.current_stage]
        if allow_needs_review and progress.status == "needs_review":
            if self._stage_was_approved(session, stage.id):
                return None
            remaining = self._remaining_required_decisions(session, stage)
            if remaining:
                return (
                    "STAGE_INCOMPLETE: simulation-critical decisions remain unresolved: "
                    + ", ".join(remaining)
                )
            return None
        if progress.status not in {"draft_ready", "awaiting_approval"}:
            return (
                "STAGE_INCOMPLETE: the stage is not draft-ready; answer the opening "
                "question until the assistant reports readiness"
            )
        remaining = self._remaining_required_decisions(session, stage)
        if remaining and not progress.review_mode:
            return (
                "STAGE_INCOMPLETE: simulation-critical decisions remain unresolved: "
                + ", ".join(remaining)
            )
        return None

    def draft_elicitation(self, session_id: str) -> dict[str, Any]:
        session = self._elicitation_engine.require_session(session_id)
        workflow, stage = self._elicitation_engine.stage_for(session)
        refusal = self._draft_readiness_refusal(session, stage)
        if refusal is not None:
            raise ValueError(refusal)
        # A specification changed outside the session is the base of a new draft; an
        # older draft is still refused as stale when approved.
        try:
            current_version = int(self.get_specification(session.specification_id)["version"])
        except KeyError:
            current_version = session.base_specification_version
        if current_version != session.base_specification_version:
            self._elicitation_store.put_base_version(session_id, current_version)
            session = self._elicitation_engine.require_session(session_id)
        provider = self._elicitation_provider(session.model_profile_id, draft=True)
        request = self._assemble_draft_request(session, workflow, stage)
        profile = self.get_model_profile(session.model_profile_id)

        def _validate_patch(text: str) -> ElicitationSpecificationPatch:
            from genesis.elicitation import _extract_json_object

            payload = _extract_json_object(text)
            if payload is None:
                raise ValueError("draft is not valid JSON")
            operations = list(payload.get("operations", []))
            kept_operations = []
            for operation in operations:
                if not isinstance(operation, dict):
                    continue
                path = str(operation.get("path", ""))
                if path == "/study/study_id":
                    continue
                if path == "/study" and isinstance(operation.get("value"), dict):
                    operation = {
                        **operation,
                        "value": {
                            key: value
                            for key, value in operation["value"].items()
                            if key != "study_id"
                        },
                    }
                kept_operations.append(operation)
            payload["operations"] = kept_operations
            patch = ElicitationSpecificationPatch.model_validate(payload)
            if patch.stage_id != stage.id:
                raise ValueError("ASSISTANT_OUTPUT_INVALID: patch must target the current stage")
            contract_errors = validate_reply_contract(
                workflow.response_schema("specification-patch.schema.json"),
                payload,
                ElicitationSpecificationPatch,
            )
            if contract_errors:
                raise ValueError("ASSISTANT_OUTPUT_INVALID: " + "; ".join(contract_errors[:5]))
            stage_for_patch = self._elicitation_engine.stage_for(session)[1]
            patch_globals = sorted(
                turn.id for turn in session.turns if turn.stage_id == stage_for_patch.id
            )
            patch_local_map = {index: global_id for index, global_id in enumerate(patch_globals, 1)}
            patch.validate_turn_references(session.turn_ids, patch_local_map)
            patch.validate_owned_paths(stage.owned_paths)
            patch.validate_base_version(session.base_specification_version)
            patch.validate_evidence()
            patch.validate_checklist_items(stage.checklist_items)
            # Validate the candidate inside the repair loop, not only its patch envelope.
            from genesis.compiler import CANONICAL
            from genesis.elicitation import apply_operations

            current_form = self._current_form_payload(
                self._specification_dir(session.specification_id), session.specification_id
            )
            projection = self._canonical_specification(current_form)
            projection["schemas"] = current_form.get("schemas", {})
            projection["prompts"] = current_form.get("prompts", {})
            candidate = apply_operations(projection, patch.operations)
            validate_protected_paths(workflow, stage, projection, candidate)
            self._validate_schema_files(candidate.get("schemas", {}))
            _validate_canonical_sections(candidate, CANONICAL)
            return patch

        try:
            # The draft call asks for json_object, not the SpecificationPatch
            # json_schema: a patch's operation values are free-form, and a
            # provider fitting nested content to the enclosing schema mangled it
            # (issue #115). The format is decided once in
            # ``_structured_elicitation_parameters``, so the first attempt and
            # every repair attempt carry the same one; the schema is still given
            # in the prompt and the reply is validated against it.
            patch, _response, attempts = self._generate_validated_elicitation_output(
                provider=provider,
                profile=profile,
                prompt=request,
                schema=workflow.response_schema("specification-patch.schema.json"),
                validator=_validate_patch,
            )
        except _ElicitationOutputFailure as exc:
            self._elicitation_store.put_assistant_attempts(session.session_id, exc.attempts)
            raise ValueError(str(exc)) from exc
        session.last_assistant_attempts = attempts
        session.stages[stage.id].review_mode = True
        self._elicitation_engine.transition(
            session,
            "awaiting_approval",
            stage_status="awaiting_approval",
            question="Review the draft, edit it, or send feedback. Approve when ready.",
            suggestions=(),
        )
        self._elicitation_store.put_pending_patch(session.session_id, patch.model_dump(mode="json"))
        self._elicitation_store.put_pending_preview(session.session_id, None)
        return self.get_elicitation(session_id)

    @staticmethod
    def _structured_elicitation_parameters(
        provider: Any,
        configured: Mapping[str, Any],
        response_model: type[BaseModel] | None = None,
    ) -> dict[str, Any]:
        """The profile's parameters plus the format GENESIS adds, if any.

        ``response_model`` is the reply model whose schema the evaluation call
        sends as ``json_schema``. The draft call passes none: its operation
        values are free-form, so it asks for ``json_object`` and keeps the
        schema in the prompt (issue #115).
        """
        parameters = dict(configured)
        try:
            capabilities = provider.capabilities()
        except (AttributeError, TypeError, ValueError):
            capabilities = None
        if capabilities is not None and bool(getattr(capabilities, "structured_output", False)):
            # json_object only asks for JSON; the evaluation's response model
            # schema also carries the enums and types the reply is validated against.
            added = (
                {"type": "json_object"}
                if response_model is None
                else {
                    "type": "json_schema",
                    "json_schema": {
                        "name": response_model.__name__,
                        "schema": response_model.model_json_schema(),
                    },
                }
            )
            parameters.setdefault("response_format", added)
        return parameters

    def _generate_validated_elicitation_output(
        self,
        *,
        provider: Any,
        profile: Mapping[str, Any],
        prompt: str,
        schema: dict[str, Any],
        validator: Callable[[str], Any],
        response_model: type[BaseModel] | None = None,
        max_repairs: int = 2,
    ) -> tuple[Any, Any, list[dict[str, Any]]]:
        """Generate typed output with at most two deterministic repair calls."""
        parameters = self._structured_elicitation_parameters(
            provider, profile.get("parameters", {}), response_model
        )
        attempts: list[dict[str, Any]] = []
        current_prompt = prompt
        last_error = "unknown validation error"
        response: Any = None
        for attempt_number in range(1, max_repairs + 2):
            try:
                response = provider.generate(
                    ProviderRequest(
                        model=str(profile["model"]),
                        prompt=current_prompt,
                        parameters=parameters,
                    )
                )
            except Exception as exc:
                attempts.append(
                    {
                        "attempt": attempt_number,
                        "status": "unavailable",
                        "error": str(exc)[:1000],
                    }
                )
                raise _ElicitationOutputFailure(
                    f"ASSISTANT_UNAVAILABLE: model call failed: {exc}", attempts
                ) from exc
            text = response.text if hasattr(response, "text") else str(response)
            degraded = _degraded_parameters(response)
            try:
                validated = validator(text)
            except (ValueError, ValidationError) as exc:
                last_error = str(exc)
                attempts.append(
                    {
                        "attempt": attempt_number,
                        "status": "invalid",
                        "request_id": getattr(response, "request_id", None),
                        "error": last_error[:1000],
                        **({"degraded_parameters": degraded} if degraded else {}),
                    }
                )
                if attempt_number > max_repairs:
                    break
                current_prompt = (
                    prompt
                    + "\n\n## Correct your previous response\n"
                    + "The response failed deterministic validation:\n"
                    + last_error[:4000]
                    + "\n\nPrevious response:\n"
                    + text[:12000]
                    + "\n\nRespond with ONLY one corrected JSON object matching this schema:\n"
                    + json.dumps(schema, indent=2)
                )
                continue
            attempts.append(
                {
                    "attempt": attempt_number,
                    "status": "valid",
                    "request_id": getattr(response, "request_id", None),
                    **({"degraded_parameters": degraded} if degraded else {}),
                }
            )
            return validated, response, attempts
        raise _ElicitationOutputFailure(
            "ASSISTANT_OUTPUT_INVALID: model output remained invalid after "
            f"{max_repairs + 1} attempts. Last validation error: {last_error}",
            attempts,
        )

    def _assemble_draft_request(self, session: Any, workflow: Any, stage: Any) -> str:
        sections = [
            workflow.instructions_text().strip(),
            "",
            f"## Stage: {stage.title} ({stage.id})",
            stage.instructions.strip(),
            "",
        ]
        session_profile_section = self._session_profile_default_section(session, stage)
        if session_profile_section is not None:
            sections += [session_profile_section, ""]
        sections.append("## Approved upstream projections")
        projections = self._approved_upstream_projections(session)
        if projections:
            for section, text in projections.items():
                sections.append(f"### {section}\n{text}")
        else:
            sections.append("(none yet)")
        if "/theory" in stage.owned_paths:
            dependencies, mechanisms = self._declared_theory_inputs(session)
            sections += ["", render_declared_theory_inputs(dependencies, mechanisms), ""]
        template_contents = []
        if stage.templates:
            for key, relpath in stage.templates.items():
                # Template bodies were resolved from the definition's own package
                # at registry load, so a session is drafted into the shape of the
                # version it recorded, not of the package the root points at now.
                body = stage.template_texts.get(key)
                if body:
                    template_contents.append(f"### template {key} ({relpath})\n{body}")
        theory_templates = []
        if "/theory" in stage.owned_paths:
            for template in workflow.theory_templates.values():
                theory_templates.append(
                    f"### {template.id}\n"
                    f"Required functions: {', '.join(template.functions)}\n"
                    + "\n".join(f"- {question}" for question in template.questions)
                )
        live_sections = {}
        try:
            live_form = self._current_form_payload(
                self._specification_dir(session.specification_id),
                session.specification_id,
            )
            live_canonical = self._canonical_specification(live_form)
            live_canonical["schemas"] = live_form.get("schemas", {})
        except Exception:
            live_canonical = {}
        for owned in stage.owned_paths:
            section = owned.strip("/") or ""
            if section in live_canonical and isinstance(live_canonical[section], dict):
                live_sections[section] = yaml.safe_dump(live_canonical[section], sort_keys=False)
        sections += [
            "Schema files: /schemas maps stable IDs to nonempty JSON Schema objects. "
            "When this stage owns /schemas, create each schema_ref required by approved "
            "process outputs, with type, properties and required describing the intended payload.",
            "## Canonical schemas (processes must be objects, never prose strings)",
            self._draft_canonical_schemas(stage),
            "## Researcher-driven draft review",
            "Generate a complete candidate from the available answers. Do not ask another "
            "clarification question. Propose minimal executable choices for missing details "
            "and list them as explicit assumptions for researcher review. "
            "Never invent empirical evidence.",
            "## Previous draft (return the complete cumulative patch against the base version)",
            json.dumps(session.pending_patch, ensure_ascii=False),
            "",
            "## Live canonical projection (stage-owned sections)",
            "\n".join(f"### {name}\n{text}" for name, text in live_sections.items())
            if live_sections
            else "(no live package yet)",
            "",
            (
                "Refine ONLY fields shown in the live projection and templates. Never "
                "invent field names. study_id is derived from the specification id - "
                "never include study_id in operations."
            ),
            "",
            "## Draft target template contents",
            "\n".join(template_contents) if template_contents else "(none)",
            "",
            "## Registered theory templates",
            "\n\n".join(theory_templates) if theory_templates else "(not applicable)",
            "",
            "## Theory mapping mandate" if "/theory" in stage.owned_paths else "",
            (
                "If you select a REGISTERED theory family (listed above), the "
                "theory.yaml process_mappings MUST map EVERY required function of "
                "that family to an existing Layer-1 process id from the approved "
                "'### openness' projection. Use ONLY process ids present there. If "
                "any required function cannot be mapped to a real process, use an "
                "unregistered/exploratory theory_family instead."
            )
            if "/theory" in stage.owned_paths
            else "",
            "",
            "## Conversation turns",
            "\n".join(
                f"turn {turn.id} ({turn.response_mode}): {turn.answer or ''}"
                for turn in session.turns
                if turn.stage_id == session.current_stage
            ),
            "",
            (
                "Produce a field-level SpecificationPatch for the stage-owned paths "
                f"{list(stage.owned_paths)}. Base specification version: "
                f"{session.base_specification_version}. Every proposed consequential "
                "value must cite supporting turns or be covered by an assumption object "
                "with the operation path in `target` and the rationale in `statement`. "
                "Supported operations: add, replace, remove. "
                f"affected_checklist_items must ONLY reference these stage checklist "
                f"ids: {list(stage.checklist_items or ())}. Respond with ONLY the "
                "patch object itself; do not echo schema metadata such as $schema "
                "or $id, and add no prose."
            ),
            "",
            "## Response schema",
            json.dumps(workflow.response_schema("specification-patch.schema.json"), indent=2),
        ]
        return "\n".join(sections)

    def _session_model_binding(self, session: Any, stage: Any) -> dict[str, str] | None:
        """The session profile's binding for a stage that owns ``/models``.

        This is the one reader shared by the drafter's request and the intent
        check: both are told the profile exactly when the stage declares models
        and the profile can be read. Only the id, provider and model are
        returned, so no credential, endpoint, timeout, pool or echo setting of
        the stored record can reach either request. A profile that cannot be
        read omits the section instead of refusing the stage: building a request
        is not the place to refuse a profile, and the draft call already fails
        with its own error when its provider cannot be resolved.
        """
        if "/models" not in stage.owned_paths:
            return None
        profile_id = str(getattr(session, "model_profile_id", "") or "")
        if not profile_id:
            return None
        try:
            profile = self._load_model_profiles().get(profile_id)
        except (OSError, ValueError, TypeError):
            return None
        if not isinstance(profile, Mapping):
            return None
        provider = profile.get("provider")
        model = profile.get("model")
        if not isinstance(provider, str) or not provider:
            return None
        if not isinstance(model, str) or not model:
            return None
        return {"id": profile_id, "provider": provider, "model": model}

    def _session_profile_default_section(self, session: Any, stage: Any) -> str | None:
        """Offer the session's own model profile as the stage's ``/models`` default.

        Only the profile id, its provider and its model are rendered, so no
        credential, endpoint, timeout, pool or echo setting of the stored record
        can reach the draft request. A profile that cannot be read omits the
        section and leaves the rest of the request as it was: building a request
        is not the place to refuse a profile, and the draft call already fails
        with its own error when its provider cannot be resolved.
        """
        binding = self._session_model_binding(session, stage)
        if binding is None:
            return None
        return "\n".join(
            [
                "## Session model profile for /models",
                f"The researcher's session runs on model profile `{binding['id']}`. Offer it "
                "as the default binding for every model the study declares:",
                f"- endpoint_ref: `{binding['id']}`",
                f"- provider: `{binding['provider']}`",
                f"- model: `{binding['model']}`",
                "These are the default binding unless the researcher's answers name another "
                "model or profile.",
            ]
        )

    @staticmethod
    def _draft_canonical_schemas(stage: Any) -> str:
        from genesis.compiler import CANONICAL

        return json.dumps(
            {
                name: model.model_json_schema()
                for name, model in CANONICAL.items()
                if "/" + name in stage.owned_paths
            }
        )

    def approve_elicitation_stage(
        self,
        session_id: str,
        *,
        approved_by: str,
        acknowledged_findings: list[str] | None = None,
    ) -> dict[str, Any]:
        """Explicit researcher approval writing a new immutable package version (IEL-010/025).

        ``acknowledged_findings`` carries the ids of intent-check contradictions
        the researcher has seen and decided to approve anyway. They are recorded
        with the approval: a finding waved through, and why, is part of the
        study's record rather than something the system forgets.

        The package edit, the approval record and the final specification
        approval are one transaction: if any refuses, the package, its registry
        rows and its metadata are as they were, and the same approval can be
        retried. Session bookkeeping is written only after those succeed.
        """
        session = self._elicitation_engine.require_session(session_id)
        # The version guard runs before any check or write: acknowledging a
        # finding writes the preview, so a session whose version is gone must be
        # refused before that could happen.
        workflow, stage = self._elicitation_engine.stage_for(session)
        if session.mode == "agent" or session.mode_changes:
            # T3: in an agent session, and in any session that has been in agent
            # mode, only the session's researcher approves a stage; an agent that
            # has left the session cannot approve in guided mode, and the check
            # precedes every acknowledgement and write.
            if approved_by != session.researcher_id:
                raise ValueError(
                    "STAGE_APPROVAL_REQUIRED: only the session's researcher can approve a stage"
                )
        elif (
            not approved_by or approved_by == "assistant" or approved_by == session.model_profile_id
        ):
            raise ValueError("STAGE_APPROVAL_REQUIRED: only the researcher can approve a stage")
        if session.mode == "guided" and session.pending_patch is not None:
            # Criterion 8: the guided path never writes code, whichever way the
            # pending patch became pending -- an agent proposal left when the
            # session returned to guided, or a kept draft restored by an advance.
            # Refuse before any acknowledgement or write, so the guarantee does
            # not rest on the preview having been cleared at the change of mode.
            pending_operations = session.pending_patch.get("operations") or []
            if any(
                isinstance(operation, Mapping) and is_code_path(str(operation.get("path", "")))
                for operation in pending_operations
            ):
                raise ValueError(
                    "PATCH_PATH_FORBIDDEN: a guided session cannot approve a draft that "
                    "writes package code"
                )
        if acknowledged_findings:
            self._acknowledge_intent_findings(session_id, acknowledged_findings)
            session = self._elicitation_engine.require_session(session_id)
        progress = session.stages[session.current_stage]
        if workflow.next_stage(session.current_stage) is None:
            incomplete_stages = [
                stage_id
                for stage_id, stage_progress in session.stages.items()
                if stage_id != session.current_stage and stage_progress.status != "approved"
            ]
            if incomplete_stages:
                raise ValueError(
                    "STAGE_INCOMPLETE: final approval requires every prior stage to be "
                    "approved: " + ", ".join(incomplete_stages)
                )
        if not (session.status == "awaiting_approval" or progress.status == "needs_review"):
            raise ValueError("STAGE_INCOMPLETE: request a draft and preview before approving")
        if progress.status == "needs_review":
            # The same readiness decision that offers the edit and the preview:
            # a never-approved stage whose decisions are open refuses here, and a
            # stage approved before is ready on its accepted sections.
            refusal = self._draft_readiness_refusal(session, stage, allow_needs_review=True)
            if refusal is not None:
                raise ValueError(refusal)
        # 1. Completion rules (generic engine over the CANDIDATE package).
        # Only the LATEST assistant evaluation decides readiness: an earlier
        # clarification is superseded when readiness was subsequently reported.
        latest_evaluation = None
        for turn in reversed(session.turns):
            if turn.evaluation:
                latest_evaluation = turn.evaluation
                break
        if progress.review_mode:
            any_consequential = False
        elif stage.critical_decisions:
            any_consequential = bool(self._remaining_required_decisions(session, stage))
        else:
            any_consequential = bool(
                latest_evaluation
                and latest_evaluation.get("status") == "needs_clarification"
                and any(
                    ambiguity.get("consequential")
                    for ambiguity in latest_evaluation.get("ambiguities", [])
                )
            )
        try:
            current = self.get_specification(session.specification_id)
        except KeyError:
            current = None
        touched: list[str] = []
        code_operations: tuple[Any, ...] = ()
        code_digest_to_guard: str | None = None
        if progress.status == "needs_review" and session.pending_patch is None:
            # Re-approval of already-published YAML: no patch required.
            if current is None:
                raise ValueError("STAGE_INCOMPLETE: no accepted package to re-approve")
            if not any(
                approval.get("stage") == stage.id
                for approval in current.get("elicitation_approvals", [])
            ):
                raise ValueError(
                    f"STAGE_INCOMPLETE: stage '{stage.id}' was never approved; request a "
                    "draft and preview before approving"
                )
            checklist_state = {
                item["id"]: item["status"]
                for item in self.get_checklist(session.specification_id)["items"]
            }
            live_validation = self._inspect_current_package(session)
            if live_validation["errors"]:
                raise ValueError(self._content_refusals(live_validation["errors"], workflow, stage))
            live_checks = completion_checks(
                checklist_state=checklist_state,
                checklist_items=stage.checklist_items,
                any_consequential_ambiguity=any_consequential,
                canonical_errors=live_validation["errors"],
            )
            failed_rules = require_completion_rules(stage, live_checks)
            if failed_rules:
                raise ValueError(self._completion_refusal(stage, checklist_state, failed_rules))
            form = self._current_form_payload(
                self._specification_dir(session.specification_id), session.specification_id
            )
            form["id"] = session.specification_id
            # Inspection runs _load, _validate and _validate_theory; compilation
            # also builds the theory execution plan, checks feedback policy and
            # resolves the schema catalog. Only the fresh-patch branch gated on
            # a real compile, so reopening a stage and re-approving through this
            # branch could finish a session with the specification approved and
            # the package refusing to compile.
            compile_errors = self._compile_errors_for(
                self._specification_dir(session.specification_id)
            )
            if compile_errors and workflow.next_stage(session.current_stage) is None:
                raise ValueError(
                    "SPECIFICATION_INVALID: the package does not compile: "
                    + attribute_specification_error(compile_errors[0], workflow, stage)
                )
            to_write = form
        else:
            if session.pending_patch is None:
                raise ValueError("STAGE_INCOMPLETE: request a draft and preview before approving")
            try:
                patch = ElicitationSpecificationPatch.model_validate(session.pending_patch)
            except ValidationError as exc:
                raise ValueError(f"ASSISTANT_OUTPUT_INVALID: {exc}") from exc
            patch.validate_base_version(session.base_specification_version)
            code_operations = tuple(
                operation for operation in patch.operations if is_code_path(str(operation.path))
            )
            if patch.unresolved_questions:
                if any_consequential:
                    raise ValueError(
                        "STAGE_INCOMPLETE: unresolved questions must be clarified before approval: "
                        + "; ".join(patch.unresolved_questions)
                    )
                # Clarification budget exhausted (or the questions are advisory): the
                # required simulation decisions are all covered/defaulted, so approval
                # proceeds and the questions are recorded as explicit deferred notes
                # instead of deadlocking the session at the turn limit.
                self._elicitation_store.record_deferred_questions(
                    session.session_id, stage.id, list(patch.unresolved_questions)
                )
            preview = session.pending_preview
            # A draft restored from a kept one has no preview yet: approving it
            # checks the draft against the revised upstream now, and the intent
            # check below still gates the approval. Every other draft keeps the
            # preview-before-approval guard the researcher is meant to review.
            if preview is None and progress.status != "needs_review":
                raise ValueError("STAGE_INCOMPLETE: request a draft and preview before approving")
            if preview is not None:
                preview_version = int(preview.get("base_package_version", -1))
                if preview_version != session.base_specification_version:
                    raise ValueError(
                        f"PATCH_BASE_STALE: preview targets version "
                        f"{preview.get('base_package_version')}, session is at "
                        f"{session.base_specification_version}"
                    )
                if current is None or int(current["version"]) != session.base_specification_version:
                    raise ValueError(
                        "PATCH_BASE_STALE: the package version changed after the preview was "
                        "generated; regenerate the preview before approving"
                    )
                live_hash = self._package_content_hash(
                    self._specification_dir(session.specification_id)
                )
                if live_hash != preview.get("package_hash"):
                    raise ValueError(
                        "PATCH_BASE_STALE: the package changed after the preview was "
                        "generated; regenerate the preview before approving"
                    )
                expected_code_digest = preview.get("code_digest")
                if expected_code_digest is not None:
                    live_code_digest = code_digest(
                        self._specification_dir(session.specification_id) / "code"
                    )
                    if live_code_digest != expected_code_digest:
                        raise ValueError(
                            "PATCH_BASE_STALE: the package code changed after the preview was "
                            "generated; regenerate the preview before approving"
                        )
            # Persisted previews can outlive compiler/workflow updates. Recheck
            # the same patch against the unchanged base before trusting either
            # cached errors or cached success; do not bypass the stale guards. A
            # restored draft goes through the same recheck, which is what
            # validates it against the revised upstream.
            preview = self.preview_elicitation_stage(session_id)["pending_preview"]
            code_digest_to_guard = preview.get("code_digest")
            if preview.get("validation", {}).get("errors"):
                # Every error by its owning stage, not only the first: one update
                # can be refused by independent checks (Issue #257's op/type and
                # performed-by rules), and showing one hid the other.
                rendered = "; ".join(
                    attribute_specification_error(error, workflow, stage)
                    for error in preview["validation"]["errors"]
                )
                raise ValueError("SPECIFICATION_INVALID: " + rendered)
            # The preview already compiles the candidate, but only cross-layer
            # validation gated approval, so a package could be approved complete
            # and still fail to compile. An intermediate stage cannot compile --
            # later layers are not elicited yet -- so this applies at the final
            # stage, where the package is meant to be whole.
            # Acknowledge-to-proceed: a contradiction between what the researcher
            # said and what the draft declares does not block approval, but it
            # cannot be passed in silence either.
            unacknowledged = blocking_findings(preview.get("intent_check"))
            if unacknowledged:
                first = unacknowledged[0]
                raise ValueError(
                    "INTENT_UNACKNOWLEDGED: the draft contradicts what you said about "
                    f"'{first['declaration']}' — you said "
                    f'"{first.get("researcher_said") or "(see the finding)"}", the draft '
                    f"declares {first['draft_says']}. Revise the draft, or approve again "
                    f"acknowledging {', '.join(item['id'] for item in unacknowledged)}."
                )
            compile_errors = preview.get("validation", {}).get("compile_errors") or []
            if compile_errors and workflow.next_stage(session.current_stage) is None:
                first = compile_errors[0]
                raise ValueError(
                    "SPECIFICATION_INVALID: the package does not compile: "
                    + attribute_specification_error(first, workflow, stage)
                )
            checks = completion_checks(
                checklist_state=preview.get("validation", {}).get("checklist", {}),
                checklist_items=stage.checklist_items,
                any_consequential_ambiguity=any_consequential,
                canonical_errors=preview.get("validation", {}).get("errors", []),
            )
            failed_rules = require_completion_rules(stage, checks)
            if failed_rules:
                raise ValueError(
                    f"STAGE_INCOMPLETE: completion rules unresolved: {', '.join(failed_rules)}"
                )
            candidate_form = dict(preview.get("candidate_form", {}))
            candidate_form["id"] = session.specification_id
            to_write = candidate_form
            touched = self._touched_sections(patch)
        final_stage = workflow.next_stage(session.current_stage) is None
        guard: Callable[[], None] | None = None
        if code_digest_to_guard is not None:
            expected_code_digest = str(code_digest_to_guard)

            def _check_approval_code() -> None:
                self._approval_code_guard(session.specification_id, expected_code_digest)

            guard = _check_approval_code
        # Only the package writes hold the transaction (and the workspace DB
        # lock); the validation, preview and intent checks above may call a model.
        with self._package_transaction(session.specification_id, guard=guard):
            if code_digest_to_guard is not None:
                self._write_approved_code(session.specification_id, code_operations)
            if current is None:
                updated = self.create_specification(to_write)
            else:
                updated = self.update_specification(
                    session.specification_id, to_write, current["version"]
                )
            new_version = int(updated["version"])
            self._record_stage_approval(
                session,
                new_version,
                approved_by,
                created_by_session=current is None,
            )
            if final_stage:
                # Before any session bookkeeping: a refusal rolls the package
                # back and leaves the stage approvable again.
                self.approve_specification(session.specification_id, new_version, approved_by)
        # 3. Advance the session base to the accepted immutable version.
        self._elicitation_store.put_base_version(session_id, new_version)
        # 4. Invalidate dependent downstream stages from data-defined rules.
        # A re-approval with no patch touches nothing, so it adds no entry; an
        # approved edit marks exactly its own dependants, as any patch does.
        invalidations: list[dict[str, Any]] = self._invalidate_downstream_stages(
            session, workflow, touched
        )
        summary = None
        for turn in reversed(session.turns):
            if turn.evaluation and turn.evaluation.get("summary"):
                summary = turn.evaluation["summary"]
                break
        self._elicitation_engine.mark_approved(session, revision=new_version, summary=summary)
        if final_stage:
            self._elicitation_store.rename_to_completed(session_id)
            self._elicitation_store.put_pending_patch(session_id, None)
            return self.get_elicitation(session_id)
        existing = list(session.invalidations)
        self._elicitation_store.put_invalidations(session_id, existing + invalidations)
        restored = self._advance_stage(session, workflow.next_stage(session.current_stage))
        if not restored:
            # A restore wrote the kept draft as the new stage's pending patch and
            # cleared its preview in the advance's own save; clearing them here
            # would throw away the draft the reopen kept (Issue #267).
            self._elicitation_store.put_pending_patch(session_id, None)
            self._elicitation_store.put_pending_preview(session_id, None)
        return self.get_elicitation(session_id)

    def _record_stage_approval(
        self,
        session: Any,
        new_version: int,
        approved_by: str,
        *,
        created_by_session: bool = False,
    ) -> None:
        """Record approval metadata (IEL-025: identity and timestamp), atomically.

        The approving session is added to the specification's ``provenance`` in
        the same atomic metadata replacement as its ``elicitation_approvals``
        entry: a session that created the specification makes it an elicitation
        record, a specification without a record is recorded as ``unknown``, and
        an existing record keeps its ``origin`` (and an imported ``imported_at``).
        """
        directory = self._specification_dir(session.specification_id)
        metadata = self.get_specification(session.specification_id)
        approvals = list(metadata.get("elicitation_approvals", []))
        entry: dict[str, Any] = {
            "stage": session.current_stage,
            "approved_by": str(approved_by),
            "at": datetime.now(UTC).isoformat(),
            "revision": new_version,
        }
        if session.pending_proposed_by:
            # The proposer's evidence outlives the pending patch this approval
            # clears, so the record says who proposed the stage and on what.
            entry["proposed_by"] = str(session.pending_proposed_by)
            proposal_evidence: list[dict[str, Any]] = []
            proposal_assumptions: list[dict[str, Any]] = []
            if session.pending_patch is not None:
                patch = ElicitationSpecificationPatch.model_validate(session.pending_patch)
                proposal_evidence = [item.model_dump(mode="json") for item in patch.evidence]
                proposal_assumptions = [item.model_dump(mode="json") for item in patch.assumptions]
            entry["evidence"] = proposal_evidence
            entry["assumptions"] = proposal_assumptions
        approvals.append(entry)
        metadata["elicitation_approvals"] = approvals
        record = metadata.get("provenance")
        if not isinstance(record, Mapping):
            record = {"origin": "elicitation" if created_by_session else "unknown"}
        record = dict(record)
        sessions = record.get("sessions")
        sessions = list(sessions) if isinstance(sessions, list) else []
        if session.session_id not in sessions:
            sessions.append(str(session.session_id))
        record["sessions"] = sessions
        metadata["provenance"] = record
        staged = directory / "metadata.json.tmp"
        staged.write_text(
            json.dumps(self._metadata_for_storage(metadata), indent=2, sort_keys=True)
        )
        os.replace(staged, directory / "metadata.json")

    def _advance_stage(self, session: Any, next_stage: Any) -> bool:
        """Make ``next_stage`` current; return whether a kept draft was restored.

        A draft held for the stage is restored in this same save, awaiting
        approval and marked for review, with its base moved to the session's
        current version so its preview validates it against the revised package.
        Restoring removes it from the store, so an older kept draft can never be
        handed to the stage over a newer one.
        """
        restored = False

        def _mutate(stored: Any) -> None:
            nonlocal restored
            stored.current_stage = next_stage.id
            stored.status = "awaiting_answer"
            stored.current_question = next_stage.opening_question
            stored.current_suggestions = ()
            progress = stored.stages[next_stage.id]
            if progress.status != "needs_review":
                progress.status = "clarifying"
            stored.pending_proposed_by = None
            held = stored.kept_drafts.pop(next_stage.id, None)
            if held is not None:
                kept = dict(held)
                kept["base_specification_version"] = stored.base_specification_version
                stored.pending_patch = kept
                stored.pending_preview = None
                stored.status = "awaiting_approval"
                stored.current_question = (
                    "Review the draft, edit it, or send feedback. Approve when ready."
                )
                restored = True

        self._elicitation_store.update(session.session_id, _mutate)
        return restored

    def _touched_sections(self, patch: Any) -> list[str]:
        sections: list[str] = []
        for operation in patch.operations:
            parts = [part for part in str(operation.path).split("/") if part]
            if len(parts) >= 2:
                sections.append(f"{parts[0]}.{parts[1]}")
            elif parts:
                sections.append(parts[0])
        return sections

    def _stage_for_section(self, workflow: Any, section: str) -> str | None:
        """Map a canonical section (e.g. 'theory.process_mappings') to its owner."""
        head = section.split(".", 1)[0]
        for stage in workflow.stages:
            for owned in stage.owned_paths:
                if owned.strip("/") == head:
                    return str(stage.id)
        return None

    @staticmethod
    def _touches_rule(touched: list[str], rule_key: str) -> bool:
        """Whether a touched section is, contains or lies under a rule key.

        One segment (a whole-section replace such as ``domain``) contains every
        rule key beneath it, so it must match them too.
        """
        return any(
            section == rule_key
            or section.startswith(rule_key + ".")
            or rule_key.startswith(section + ".")
            for section in touched
        )

    def _invalidate_downstream_stages(
        self, session: Any, workflow: Any, touched: list[str]
    ) -> list[dict[str, Any]]:
        invalidations: list[dict[str, Any]] = []
        stage_ids = [stage.id for stage in workflow.stages]
        current_index = stage_ids.index(session.current_stage)
        for rule_key, targets in workflow.invalidation.items():
            if not self._touches_rule(touched, rule_key):
                continue
            for target in targets:
                downstream = self._stage_for_section(workflow, target)
                if downstream is None or downstream not in stage_ids:
                    continue
                if stage_ids.index(downstream) <= current_index:
                    continue
                progress = session.stages.get(downstream)
                # A stage still being answered is affected as much as one already
                # drafted; leaving "clarifying" out gave its researcher no sign
                # that the layer under it had changed.
                if progress is None or progress.status not in {
                    "approved",
                    "awaiting_approval",
                    "clarifying",
                    "draft_ready",
                    "needs_review",
                }:
                    continue
                self._elicitation_store.mark_stage_needs_review(
                    session.session_id, downstream, rule_key
                )
                invalidations.append(
                    {
                        "stage": downstream,
                        "reason": f"{rule_key} changed during {session.current_stage} revision",
                        "affected_paths": [rule_key],
                    }
                )
        return invalidations

    def _predicted_invalidations(
        self, workflow: Any, patch: Any, current_stage: str | None = None
    ) -> list[dict[str, Any]]:
        """What approving this patch would actually make stale.

        The preview returned every rule target unconditionally while approval
        skips any target that is not strictly downstream, so the researcher was
        told an already-approved upstream layer had gone stale -- reachable
        through the default workflow's `domain.states: [openness.inputs, ...]`
        rule.
        """
        touched = self._touched_sections(patch)
        result: list[dict[str, Any]] = []
        stage_ids = [stage.id for stage in workflow.stages]
        current_index = (
            stage_ids.index(current_stage)
            if current_stage is not None and current_stage in stage_ids
            else None
        )
        for rule_key, targets in workflow.invalidation.items():
            if not self._touches_rule(touched, rule_key):
                continue
            for target in targets:
                mapped = self._stage_for_section(workflow, target)
                if mapped and current_index is not None:
                    # The same filter _invalidate_downstream_stages applies.
                    if mapped not in stage_ids or stage_ids.index(mapped) <= current_index:
                        continue
                if mapped:
                    result.append(
                        {
                            "stage": mapped,
                            "reason": f"{rule_key} changes; {target} becomes stale",
                            "affected_paths": [target],
                        }
                    )
        return result

    def _elicitation_package_provenance(self, directory: Path) -> dict[str, Any] | None:
        """The stored specification's record, only when its origin is elicitation.

        The record is read from the stored specification's ``metadata.json``,
        never from the candidate copy. The session compiles pass it only for an
        exact ``"elicitation"`` origin; every other origin, a non-mapping or a
        missing record passes nothing, preserving the imported-session rule
        (#321).
        """
        try:
            metadata = json.loads((directory / "metadata.json").read_text())
        except (OSError, ValueError):
            return None
        if not isinstance(metadata, Mapping):
            return None
        record = metadata.get("provenance")
        if not isinstance(record, Mapping) or record.get("origin") != "elicitation":
            return None
        return dict(record)

    def _compile_errors_for(self, directory: Path) -> list[dict[str, Any]]:
        """What a real compilation of this package would refuse.

        The preview runs this over a candidate copy; re-approval needs the same
        answer about the package on disk, and inspection is not it. The stored
        specification's elicitation record, when it has one, reaches the
        compiler so the evidence check is applied here as in the preview.
        """
        from genesis.compiler import ValidationIssue

        with tempfile.TemporaryDirectory() as staging:
            try:
                StudyCompiler(
                    directory,
                    theory_templates=self._workflow_registry.theory_templates(),
                    stored=True,
                    package_provenance=self._elicitation_package_provenance(directory),
                ).compile(Path(staging) / "build")
            except ValidationIssue as exc:
                return [
                    {
                        "code": getattr(issue, "code", "COMPILE"),
                        "path": getattr(issue, "json_pointer", ""),
                        "source_file": getattr(issue, "source_file", ""),
                        "message": getattr(issue, "message", str(issue)),
                    }
                    for issue in exc.issues
                ]
            except (OSError, ValueError) as exc:
                return [
                    {
                        "code": "PACKAGE_INVALID",
                        "path": "",
                        "source_file": "package",
                        "message": str(exc),
                    }
                ]
        return []

    @staticmethod
    def _content_refusal(error: Mapping[str, Any], workflow: Any, stage: Any) -> str:
        """A content refusal naming the error, its stage and the action.

        The rule id alone (``completion rules unresolved:
        canonical_schema_valid``) told the researcher nothing they could act on
        (finding U). The attributed error says which section and which stage own
        it; this adds whether to edit the stage in hand or reopen an earlier one.
        """
        return "SPECIFICATION_INVALID: " + GenesisService._content_refusal_detail(
            error, workflow, stage
        )

    @staticmethod
    def _content_refusal_detail(error: Mapping[str, Any], workflow: Any, stage: Any) -> str:
        """One error's attributed text and the action that clears it, unprefixed."""
        attributed = attribute_specification_error(error, workflow, stage)
        if "owned by this stage" in attributed:
            action = "Edit this stage's sections and approve the edit."
        elif "owned by the '" in attributed:
            action = "Reopen that stage, edit its sections and approve the edit."
        else:
            action = "Correct the stored package and approve it again."
        return f"{attributed}. {action}"

    @staticmethod
    def _content_refusals(errors: Iterable[Mapping[str, Any]], workflow: Any, stage: Any) -> str:
        """A content refusal naming every error, each with its stage and action.

        The unchanged re-approval of a marked stage reads the accepted package,
        which can hold several independent errors at once: a ``GUIDED_NEEDS_STUDY_CODE``
        per process that needs study code, or unrelated errors from the same
        inspection. Raising only the first hid the rest until the researcher
        repaired them one approval at a time (finding B1 of the milestone review
        #283). The fresh-draft path renders every error too, so both agree.
        """
        return "SPECIFICATION_INVALID: " + "; ".join(
            GenesisService._content_refusal_detail(error, workflow, stage) for error in errors
        )

    @staticmethod
    def _completion_refusal(
        stage: Any,
        checklist_state: Mapping[str, str],
        failed_rules: list[str],
    ) -> str:
        """The completion refusal, naming the checklist items still open."""
        message = f"STAGE_INCOMPLETE: completion rules unresolved: {', '.join(failed_rules)}"
        if "required_checklist_complete" in failed_rules:
            incomplete = [
                item
                for item in stage.checklist_items
                if checklist_state.get(item) not in {"complete", "not_applicable"}
            ]
            if incomplete:
                message += "; checklist items not complete: " + ", ".join(incomplete)
        return message

    def _inspect_current_package(self, session: Any) -> dict[str, Any]:
        workflow, stage = self._elicitation_engine.stage_for(session)
        directory = self._specification_dir(session.specification_id)
        report = (
            StudyAssistant(theory_templates=self._workflow_registry.theory_templates())
            .inspect_package(directory)
            .as_dict()
        )
        issues = report.get("issues", []) if isinstance(report, dict) else []
        # The preview's stage-scoped reading, not every error of the package: an
        # error the domain stage will clear must not refuse theory's unchanged
        # approval (finding U).
        errors, warnings = stage_scoped_issues(issues, workflow=workflow, stage=stage)
        # The unchanged re-approval of an openness stage reached through a reopen
        # reads the accepted package, so it shares the preview's guided refusal:
        # a process whose executor needs study code cannot be approved here either.
        errors = [
            *errors,
            *guided_needs_study_code_issues(
                directory,
                workflow=workflow,
                stage=stage,
                agent_session=session.mode == "agent",
            ),
            *stage_declaration_issues(
                directory,
                stage=stage,
                package_provenance=self._elicitation_package_provenance(directory),
            ),
        ]

        def _entry(item: Mapping[str, Any]) -> dict[str, Any]:
            # The normalized assistant issue carries json_pointer/source_file;
            # reading 'path' alone lost the location, so every refusal arrived
            # without saying which layer it came from.
            return {
                "code": item.get("code"),
                "path": item.get("path") or item.get("json_pointer") or "",
                "source_file": item.get("source_file") or "",
                "message": item.get("message", ""),
            }

        return {
            "errors": [_entry(item) for item in errors],
            "warnings": [_entry(item) for item in warnings],
        }

    def _require_expected_version(self, session_id: str, expected_version: Any) -> None:
        if expected_version is None:
            return
        session = self._elicitation_engine.require_session(session_id)
        if int(expected_version) != session.base_specification_version:
            raise ValueError(
                f"PATCH_BASE_STALE: expected package version {expected_version}, "
                f"session is at {session.base_specification_version}"
            )

    def revise_elicitation_stage(self, session_id: str) -> dict[str, Any]:
        session = self._elicitation_engine.require_session(session_id)
        # The version guard comes first: a session whose version is not held must
        # not enter review mode or be written, whatever the action would do.
        self._elicitation_engine.stage_for(session)
        if session.status != "awaiting_approval":
            raise ValueError(
                f"ELICITATION_STATE_CONFLICT: session is {session.status}, not awaiting_approval"
            )
        session.stages[session.current_stage].review_mode = True
        self._elicitation_engine.transition(
            session,
            "awaiting_approval",
            question="Send feedback to regenerate the draft, or edit and approve it.",
            suggestions=(),
        )
        return self.get_elicitation(session_id)

    def edit_elicitation_draft(
        self, session_id: str, filename: str, content: str
    ) -> dict[str, Any]:
        """Preview a researcher's YAML edit without changing the accepted package."""
        session = self._elicitation_engine.require_session(session_id)
        # Resolve the recorded version before the action's own state checks, so a
        # version that is no longer held is refused as such and nothing is written.
        workflow, stage = self._elicitation_engine.stage_for(session)
        no_pending_draft = session.pending_patch is None
        if (
            not no_pending_draft
            and session.status != "awaiting_approval"
            and session.stages[session.current_stage].status != "needs_review"
        ):
            raise ValueError("ELICITATION_STATE_CONFLICT: generate a draft before editing")
        if no_pending_draft:
            # With no draft to edit, the edit starts from an empty patch over the
            # accepted package. The gate is draft_elicitation's own for a stage
            # it would draft; a marked stage is the review path's to allow.
            refusal = self._draft_readiness_refusal(session, stage, allow_needs_review=True)
            if refusal is not None:
                raise ValueError(refusal)
            patch = ElicitationSpecificationPatch(
                stage_id=stage.id,
                base_specification_version=session.base_specification_version,
                operations=(),
            )
            payload = patch.model_dump(mode="json")
        else:
            patch = ElicitationSpecificationPatch.model_validate(session.pending_patch)
            payload = patch.model_dump(mode="json")
        code_path = "/" + filename
        if is_code_path(code_path):
            return self._edit_code_file(
                session, stage, filename, code_path, content, no_pending_draft, payload
            )
        section = filename.removesuffix(".yaml")
        path = "/" + section
        if filename != section + ".yaml" or path not in stage.owned_paths:
            raise ValueError("PATCH_PATH_FORBIDDEN: edit a section owned by this stage")
        value = yaml.safe_load(content)
        if not isinstance(value, dict):
            raise ValueError("VALIDATION_ERROR: YAML section must be a mapping")
        remaining_operations = [
            op
            for op in payload["operations"]
            if op["path"] != path and not op["path"].startswith(path + "/")
        ]
        payload["operations"] = remaining_operations + [
            {"op": "replace", "path": path, "value": value}
        ]
        # Refuse before recording the edit: a section the current stage owns may
        # still carry a path a stage earlier in the workflow owns more
        # specifically, and a refused edit leaves the session byte-identical.
        probe = ElicitationSpecificationPatch(
            stage_id=stage.id,
            base_specification_version=session.base_specification_version,
            operations=tuple(
                ElicitationPatchOperation.model_validate(operation)
                for operation in payload["operations"]
            ),
        )
        current_form = self._current_form_payload(
            self._specification_dir(session.specification_id), session.specification_id
        )
        current_canonical = self._canonical_specification(current_form)
        current_canonical["schemas"] = current_form.get("schemas", {})
        current_canonical["prompts"] = current_form.get("prompts", {})
        # A pending patch may carry code operations; they are not canonical
        # section operations and must not be applied or validated as such.
        canonical_operations = tuple(
            operation for operation in probe.operations if not is_code_path(operation.path)
        )
        validate_protected_paths(
            workflow,
            stage,
            current_canonical,
            apply_operations(current_canonical, canonical_operations),
        )
        before = session.model_copy(deep=True)
        if no_pending_draft:
            # A successful edit leaves the stage where a successful draft leaves
            # it. Setting review_mode first keeps the edit turn out of the
            # clarification count, as record_researcher_answer does for a draft.
            session.stages[session.current_stage].review_mode = True
        turn = self._elicitation_engine.record_researcher_answer(
            session, answer=f"Manual edit of {filename}:\n{content}", response_mode="edited"
        )
        remaining_paths = [op["path"] for op in remaining_operations]

        def _within_edited(target: str) -> bool:
            return target == path or target.startswith(path + "/")

        def _covers_remaining(target: str) -> bool:
            return any(covers_operation(target, op_path) for op_path in remaining_paths)

        # The researcher's edit is the evidence for the section they edited; the
        # draft's own items are kept only where the draft's evidence check would
        # still tie them to an operation the edit kept.
        payload["evidence"] = [
            item
            for item in payload["evidence"]
            if not _within_edited(item["target"]) and _covers_remaining(item["target"])
        ]
        payload["assumptions"] = [
            item
            for item in payload["assumptions"]
            if not _within_edited(item["target"]) and _covers_remaining(item["target"])
        ]
        payload["evidence"].append({"target": path, "source_turns": [turn.id]})
        edited = ElicitationSpecificationPatch.model_validate(payload)
        edited.model_copy(
            update={
                "operations": tuple(
                    operation for operation in edited.operations if not is_code_path(operation.path)
                )
            }
        ).validate_owned_paths(stage.owned_paths)
        edited.validate_evidence()
        try:
            if no_pending_draft and session.stages[session.current_stage].status != "needs_review":
                # A stage a reopen marked stays needs_review until it is
                # approved; the reviewed patch is what its approval writes.
                self._elicitation_engine.transition(
                    session,
                    "awaiting_approval",
                    stage_status="awaiting_approval",
                    question="Review the draft, edit it, or send feedback. Approve when ready.",
                    suggestions=(),
                )
            self._elicitation_store.put_pending_patch(session_id, edited.model_dump(mode="json"))
            self._elicitation_store.put_pending_preview(session_id, None)
            return self.preview_elicitation_stage(session_id)
        except Exception:
            self._elicitation_store.update(
                session_id, lambda stored: stored.__dict__.update(before.__dict__)
            )
            raise

    def _edit_code_file(
        self,
        session: Any,
        stage: Any,
        filename: str,
        path: str,
        content: str,
        no_pending_draft: bool,
        payload: dict[str, Any],
    ) -> dict[str, Any]:
        """Store a researcher's whole-text edit of one package code file."""
        name = code_file_name(path)
        if name is None:
            raise ValueError(
                "PATCH_PATH_FORBIDDEN: edit a file named code/<module>.py or code/declarations.yaml"
            )
        if session.mode != "agent":
            raise ValueError("PATCH_PATH_FORBIDDEN: a guided session cannot edit package code")
        if not isinstance(content, str) or not content:
            raise ValueError("VALIDATION_ERROR: a code file edit needs non-empty content")
        directory = self._specification_dir(session.specification_id)
        live_file = directory / "code" / name
        operation = {
            "op": "replace" if live_file.is_file() else "add",
            "path": path,
            "value": content,
        }
        # Refuse a path or stage the preview would refuse before recording the
        # edit, so a refused edit leaves the session store byte-identical.
        self._patch_preview.validate_code_operations(
            (ElicitationPatchOperation.model_validate(operation),),
            stage=stage,
            live_directory=directory,
        )
        remaining_operations = [op for op in payload["operations"] if op["path"] != path]
        payload["operations"] = remaining_operations + [operation]
        before = session.model_copy(deep=True)
        if no_pending_draft:
            session.stages[session.current_stage].review_mode = True
        turn = self._elicitation_engine.record_researcher_answer(
            session, answer=f"Manual edit of {filename}:\n{content}", response_mode="edited"
        )
        remaining_paths = [op["path"] for op in remaining_operations]

        def _within_edited(target: str) -> bool:
            return target == path

        def _covers_remaining(target: str) -> bool:
            return any(covers_operation(target, op_path) for op_path in remaining_paths)

        payload["evidence"] = [
            item
            for item in payload["evidence"]
            if not _within_edited(item["target"]) and _covers_remaining(item["target"])
        ]
        payload["assumptions"] = [
            item
            for item in payload["assumptions"]
            if not _within_edited(item["target"]) and _covers_remaining(item["target"])
        ]
        payload["evidence"].append({"target": path, "source_turns": [turn.id]})
        edited = ElicitationSpecificationPatch.model_validate(payload)
        edited.model_copy(
            update={
                "operations": tuple(
                    operation for operation in edited.operations if not is_code_path(operation.path)
                )
            }
        ).validate_owned_paths(stage.owned_paths)
        self._patch_preview.validate_code_operations(
            tuple(operation for operation in edited.operations if is_code_path(operation.path)),
            stage=stage,
            live_directory=directory,
        )
        edited.validate_evidence()
        try:
            if no_pending_draft and session.stages[session.current_stage].status != "needs_review":
                self._elicitation_engine.transition(
                    session,
                    "awaiting_approval",
                    stage_status="awaiting_approval",
                    question="Review the draft, edit it, or send feedback. Approve when ready.",
                    suggestions=(),
                )
            self._elicitation_store.put_pending_patch(
                session.session_id, edited.model_dump(mode="json")
            )
            self._elicitation_store.put_pending_preview(session.session_id, None)
            return self.preview_elicitation_stage(session.session_id)
        except Exception:
            self._elicitation_store.update(
                session.session_id,
                lambda stored: stored.__dict__.update(before.__dict__),
            )
            raise

    def reopen_elicitation_stage(self, session_id: str, stage_id: str) -> dict[str, Any]:
        session = self._elicitation_engine.require_session(session_id)
        workflow = self._elicitation_engine.workflow_for(session)
        progress = session.stages.get(stage_id)
        if progress is None or progress.status != "approved":
            raise ValueError(f"ELICITATION_STATE_CONFLICT: stage '{stage_id}' is not approved")
        stage_ids = [item.id for item in workflow.stages]
        reopened_index = stage_ids.index(stage_id)
        configured_dependants = set(workflow.dependants_of(stage_id))
        invalidations: list[dict[str, Any]] = []
        for downstream in workflow.stages[reopened_index + 1 :]:
            if downstream.id not in configured_dependants:
                continue
            progress = session.stages.get(downstream.id)
            if progress is None or progress.status in {"not_started", "needs_review"}:
                continue
            invalidations.append(
                {
                    "stage": downstream.id,
                    "reason": f"Upstream stage '{stage_id}' was reopened for revision",
                    "affected_paths": list(workflow.invalidation),
                }
            )
        if invalidations:
            self._elicitation_store.mark_stages_needs_review(
                session_id, [(item["stage"], item["reason"]) for item in invalidations]
            )

        def _mutate(stored: Any) -> None:
            # A draft pending on the stage the session is on is kept for that
            # stage in this same save that replaces it, so a session read after
            # the reopen never shows the draft both lost and not held. It is
            # not restored until the advance that makes its stage current again.
            pending_draft = stored.pending_patch
            if pending_draft is not None:
                pending_stage = str(pending_draft.get("stage_id", ""))
                if pending_stage in configured_dependants:
                    stored.kept_drafts[pending_stage] = dict(pending_draft)
            # Reopening leaves the stage where a successful draft leaves it: in
            # review, with a pending patch over the accepted package that has no
            # operations yet. Previewing and approving that patch writes the
            # accepted sections unchanged, so a small change is one edit rather
            # than a new answer and a model draft. The stage's clarification
            # progress and decisions are kept.
            patch = ElicitationSpecificationPatch(
                stage_id=stage_id,
                base_specification_version=stored.base_specification_version,
                operations=(),
            )
            stored.current_stage = stage_id
            stored.status = "awaiting_approval"
            stored.current_question = (
                "Review the draft, edit it, or send feedback. Approve when ready."
            )
            stored.current_suggestions = ()
            stored.pending_patch = patch.model_dump(mode="json")
            stored.pending_preview = None
            stored.pending_proposed_by = None
            stored.invalidations = invalidations
            progress = stored.stages[stage_id]
            progress.status = "awaiting_approval"
            progress.review_mode = True

        self._elicitation_store.update(session_id, _mutate)
        return self.get_elicitation(session_id)

    def preview_elicitation_stage(self, session_id: str) -> dict[str, Any]:
        """Deterministic YAML preview of the pending stage patch (IEL-024)."""
        session = self._elicitation_engine.require_session(session_id)
        workflow, stage = self._elicitation_engine.stage_for(session)
        no_pending_patch = session.pending_patch is None
        if no_pending_patch:
            # A stage a reopen marked and that was approved before has its
            # accepted sections as the draft, like a reopened stage's empty
            # patch. A never-approved stage has no reviewed draft to preview
            # before an edit creates one; its readiness decides the refusal.
            refusal = self._draft_readiness_refusal(session, stage, allow_needs_review=True)
            if refusal is not None:
                raise ValueError(refusal)
            if not (
                session.stages[session.current_stage].status == "needs_review"
                and self._stage_was_approved(session, session.current_stage)
            ):
                raise ValueError(
                    "ELICITATION_STATE_CONFLICT: no pending patch; request a draft first"
                )
            patch = ElicitationSpecificationPatch(
                stage_id=stage.id,
                base_specification_version=session.base_specification_version,
                operations=(),
            )
        else:
            try:
                patch = ElicitationSpecificationPatch.model_validate(session.pending_patch)
            except ValidationError as exc:
                raise ValueError(f"ASSISTANT_OUTPUT_INVALID: {exc}") from exc
        expected = {
            name: getattr(session, name)
            for name in (
                "pending_preview",
                "pending_patch",
                "current_stage",
                "base_specification_version",
            )
        }
        current_form = self._current_form_payload(
            self._specification_dir(session.specification_id), session.specification_id
        )
        preview = self._patch_preview.preview(
            patch=patch,
            stage=stage,
            workflow=workflow,
            current_form=current_form,
            source_turn_ids=session.turn_ids,
            package_hash=self._package_content_hash(
                self._specification_dir(session.specification_id)
            ),
            package_provenance=self._elicitation_package_provenance(
                self._specification_dir(session.specification_id)
            ),
            live_directory=self._specification_dir(session.specification_id),
            # The overlay is for agent sessions only: a guided session still
            # refuses every code operation, and its preview carries no code keys.
            code_operations=session.mode == "agent",
        )
        preview["invalidations"] = self._predicted_invalidations(
            workflow, patch, session.current_stage
        )
        previous_check = dict((session.pending_preview or {}).get("intent_check") or {})
        if no_pending_patch:
            # A marked stage previewed before any edit shows its accepted
            # sections unchanged, so there is no new draft for the check to
            # read. Reaching or previewing it makes no model call; an edit
            # leaves a pending patch and its preview runs the check, and the
            # reopened stage's empty patch keeps it, as before.
            preview["intent_check"] = {
                "status": "not_run",
                "reason": (
                    "the stage's accepted sections are shown unchanged; "
                    "edit the stage to run the intent check"
                ),
                "findings": [],
                "acknowledged": [
                    str(item) for item in previous_check.get("acknowledged", []) or ()
                ],
            }
        else:
            # Carry forward acknowledgements already made against identical
            # findings, so regenerating a preview does not silently re-arm the
            # gate.
            preview["intent_check"] = self._intent_check(session, stage, preview, previous_check)
        # Compare-and-set: the work above may call a model, and an approval or
        # acknowledgement can have written the session meanwhile (E8).
        self._elicitation_store.put_pending_preview_if(session_id, preview, expected)
        return self.get_elicitation(session_id)

    def _acknowledge_intent_findings(self, session_id: str, finding_ids: list[str]) -> None:
        """Record that the researcher has seen these contradictions and accepts them."""
        session = self._elicitation_engine.require_session(session_id)
        preview = dict(session.pending_preview or {})
        check = dict(preview.get("intent_check") or {})
        known = {
            str(finding.get("id"))
            for finding in check.get("findings", []) or ()
            if isinstance(finding, Mapping)
        }
        unknown = sorted({str(item) for item in finding_ids} - known)
        if unknown:
            # Acknowledging an id this preview does not carry would silently do
            # nothing, leaving the researcher believing they had cleared it.
            raise ValueError(
                "INTENT_ACK_UNKNOWN: no finding in the current preview has id "
                f"{', '.join(unknown)}; regenerate the preview and use the ids it reports"
            )
        check["acknowledged"] = sorted(
            {*(str(item) for item in check.get("acknowledged", []) or ()), *finding_ids}
        )
        preview["intent_check"] = check
        self._elicitation_store.put_pending_preview(session_id, preview)

    def _intent_check(
        self,
        session: Any,
        stage: Any,
        preview: Mapping[str, Any],
        previous: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Ask whether the drafted stage says what the researcher said (gap A).

        Advisory by construction: any failure to run, or to parse a reply, is
        recorded and the preview proceeds. A check that can break the flow would
        be routed around, and then it protects nothing.

        An identical question is never asked twice. Approval re-previews before
        it trusts anything, and a second reading of the same draft returns
        different findings with different ids -- which silently voided the
        acknowledgement the researcher had just given, and paid for a model call
        to do it.
        """
        acknowledged = [str(item) for item in previous.get("acknowledged", []) or ()]
        if os.environ.get("GENESIS_INTENT_CHECK", "1") not in {"1", "true", "TRUE"}:
            return {"status": "disabled", "findings": [], "acknowledged": acknowledged}
        owned = {path.strip("/") for path in stage.owned_paths}
        files = preview.get("yaml_files") or {}
        under_review = {
            name: text for name, text in files.items() if name.removesuffix(".yaml") in owned
        }
        upstream = {
            name: text for name, text in files.items() if name.removesuffix(".yaml") not in owned
        }
        if not under_review:
            return {"status": "not_applicable", "findings": [], "acknowledged": acknowledged}
        request = assemble_intent_request(
            [(turn.stage_id, turn.answer or "") for turn in session.turns],
            stage.id,
            under_review,
            upstream,
            stage.intent_check,
            assumptions=preview.get("assumptions"),
            model_profile=self._session_model_binding(session, stage),
        )
        digest = hashlib.sha256(request.encode()).hexdigest()[:16]
        if previous.get("status") == "ok" and previous.get("request_digest") == digest:
            # Same turns, same draft: the answer cannot have changed, and asking
            # again would renumber the findings under the researcher.
            return {**dict(previous), "acknowledged": acknowledged}
        try:
            provider = self._elicitation_provider(session.model_profile_id)
            response = provider.generate(
                ProviderRequest(
                    model=str(self.get_model_profile(session.model_profile_id)["model"]),
                    system=INTENT_SYSTEM,
                    prompt=request,
                    parameters={"temperature": 0.1},
                )
            )
            findings = parse_intent_findings(str(response.text))
        except Exception as exc:  # advisory: never fail the preview
            return {
                "status": "unavailable",
                "reason": f"{type(exc).__name__}: {exc}"[:400],
                "findings": [],
                "acknowledged": acknowledged,
            }
        known = {finding["id"] for finding in findings}
        return {
            "status": "ok",
            "model_profile": session.model_profile_id,
            "request_digest": digest,
            "findings": findings,
            "acknowledged": [item for item in acknowledged if item in known],
        }

    def cancel_elicitation(self, session_id: str) -> dict[str, Any]:
        self._elicitation_engine.cancel(session_id)
        # Discard the unfinished session (IEL-012 in-memory contract).
        self._elicitation_store.delete(session_id)
        return {"session_id": session_id, "status": "cancelled"}

    def list_elicitation_workflows(self) -> list[dict[str, Any]]:
        return [self._workflow_projection(workflow) for workflow in self._workflow_registry.list()]

    def get_elicitation_workflow(
        self, workflow_id: str, version: str | None = None
    ) -> dict[str, Any]:
        return self._workflow_projection(self._workflow_registry.get(workflow_id, version))

    @staticmethod
    def _workflow_projection(workflow: Any) -> dict[str, Any]:
        return {
            "id": workflow.id,
            "version": workflow.version,
            "title": workflow.title,
            "session_persistence": workflow.session_persistence,
            "stages": [
                {
                    "id": stage.id,
                    "title": stage.title,
                    "opening_question": stage.opening_question,
                    "owned_paths": list(stage.owned_paths),
                    "checklist_items": list(stage.checklist_items),
                    "ambiguity_topics": list(stage.ambiguity_topics),
                    "depends_on": list(stage.depends_on),
                    "completion_rules": [rule.model_dump() for rule in stage.completion_rules],
                    "approval_required": stage.approval_required,
                }
                for stage in workflow.stages
            ],
            "invalidation": {key: list(value) for key, value in workflow.invalidation.items()},
            "theory_templates": sorted(workflow.theory_templates),
        }

    def _answer_pool_provider(self, configured: Mapping[str, Any]) -> Any:
        """Build a local answer-pool provider from a model profile.

        Declared rather than injected, so a pooled run is a property of the
        profile the run resolved and is recorded as such. The pool file stays
        outside the package: it is test scaffolding, not part of a study.
        """
        pool_ref = configured.get("pool")
        if not isinstance(pool_ref, str) or not pool_ref:
            raise ValueError("ANSWER_POOL: profile requires a 'pool' path")
        pool_path = self.resolve_path(pool_ref)
        if not pool_path.is_file():
            raise ValueError(f"ANSWER_POOL: pool file not found: {pool_ref}")
        try:
            pool = json.loads(pool_path.read_text())
        except json.JSONDecodeError as exc:
            raise ValueError(f"ANSWER_POOL: pool file is not valid JSON: {pool_ref}") from exc
        if not isinstance(pool, dict) or not pool:
            raise ValueError("ANSWER_POOL: pool must be a non-empty object keyed by process id")
        echo = configured.get("echo")
        return AnswerPoolProvider(
            pool,
            seed=int(configured.get("seed", 0)),
            echo=echo if isinstance(echo, Mapping) else None,
        )

    def _profile_identity(self, configured: Mapping[str, Any]) -> str:
        """The endpoint identity recorded for a resolved model profile.

        A live profile keeps exactly the identity it always had. A pooled one
        also carries its pool, seed, echo patterns and the pool file's digest:
        without them two different pools resolved to the same identity, so a
        pooled run could change its answers with nothing in the manifest to
        show it.
        """
        identity: dict[str, Any] = {
            "base_url": configured.get("base_url"),
            "model": configured.get("model"),
            "timeout": configured.get("timeout"),
            "provider": configured.get("provider"),
        }
        if configured.get("provider") == "answer-pool":
            pool_ref = configured.get("pool")
            digest = None
            if isinstance(pool_ref, str) and pool_ref:
                try:
                    pool_path = self.resolve_path(pool_ref)
                    if pool_path.is_file():
                        digest = _file_digest(pool_path)
                except ValueError:
                    digest = None
            identity.update(
                {
                    "pool": pool_ref,
                    "seed": configured.get("seed"),
                    "echo": configured.get("echo"),
                    "pool_sha256": digest,
                }
            )
        return hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:16]

    def _provider_fail_safe(self, builder: Any, profile_id: str) -> tuple[str, Any]:
        provider = builder(profile_id)
        return getattr(provider, "provider", "unknown"), provider

    def retention_enforce(self, run_id: str) -> dict[str, Any]:
        """Enforce retention policies against durable storage (AW-20).

        Runs whose processes declare a purge retention remove raw-response
        artifact payloads from the object-linked artifacts table.
        """
        run = self.get_run(run_id)
        build_ref = run.get("build") or run.get("build_path")
        if not build_ref:
            return {"run_id": run_id, "purged_rows": 0, "policy": "none"}
        build_path = self.resolve_path(build_ref)
        processes = json.loads((build_path / "processes.json").read_text())
        purging = self._purging_processes(processes)
        if not purging:
            return {"run_id": run_id, "purged_rows": 0, "policy": "retain"}
        # Only the declaring processes' artifacts are redacted, and only their raw
        # responses: one purging process must not strip every artifact in the run.
        purged = self.persistence.retention_purge(run_id, purging)
        return {
            "run_id": run_id,
            "purged_rows": purged,
            "policy": "purge",
            "processes": sorted(purging),
        }

    def export_preview(self, run_id: str) -> dict[str, Any]:
        """List exported content and enumerate sensitive classes before writing (AW-20)."""
        run = self.get_run(run_id)
        artifacts = self.artifacts_for_run(run_id)
        # A record holds a provider body wherever the purge would replace one;
        # looking only for an output named "response" counted none of them.
        raw_responses = sum(1 for artifact in artifacts if _redact_raw_responses(artifact)[1])
        build_ref = run.get("build") or run.get("build_path")
        processes_file = self.resolve_path(build_ref) / "processes.json" if build_ref else None
        purges = bool(
            processes_file is not None
            and processes_file.is_file()
            and self._retention_purges_raw(json.loads(processes_file.read_text()))
        )
        return {
            "run_id": run_id,
            "status": run["status"],
            "files": [
                "outcomes.json",
                "outcomes.csv",
                "outcomes.parquet",
                "run_manifest.json",
                "events.json",
                "events.parquet",
                "artifacts.json",
                "artifacts.parquet",
                "states.json",
                "states.parquet",
                "package/*.yaml",
            ],
            "sensitive": {
                "raw_responses": raw_responses,
                "credentials_stored": False,
            },
            "retention_policy": {
                "purge_raw_responses": purges,
            },
        }

    def export_run(
        self,
        run_id: str,
        output: str | Path,
        *,
        mode: str = ExportMode.EXPLORATION,
    ) -> list[Path]:
        """Export run evidence as a capability-labelled bundle (EVD-001/002).

        ``exploration`` (default) exports retained evidence and stored outcome
        snapshots. ``reproducibility`` requires the run-pinned package closure,
        build and execution manifest, and fails with a completeness report if
        any required input is absent; it never silently downgrades to explore.
        Package files come exclusively from the run-pinned closure, not the
        editable package. The bundle is written to a fresh staging directory,
        verify the manifest, then atomically published, refusing to overwrite
        an existing destination.
        """
        # An unknown spelling is refused rather than compared: the branches below
        # test equality, so "Reproducibility" took the exploration path while the
        # manifest recorded the caller's text as the bundle's export mode.
        if mode not in (ExportMode.EXPLORATION, ExportMode.REPRODUCIBILITY):
            raise ValueError(
                f"EXPORT_MODE: unknown export mode {mode!r}; use "
                f"'{ExportMode.EXPLORATION}' or '{ExportMode.REPRODUCIBILITY}'"
            )
        destination = self.resolve_path(output).resolve()
        if destination.exists():
            raise ValueError(
                f"EXPORT_DESTINATION: refuses to overwrite existing destination {destination}"
            )
        staging = stage_bundle(destination)
        try:
            paths = self._write_bundle(run_id, staging, mode=mode)
            publish_bundle(staging, destination)
        except Exception:
            shutil.rmtree(staging, ignore_errors=True)
            raise
        # The staging directory was atomically renamed to the final
        # destination; remap the returned paths so they point at real files.
        return [
            destination / path.relative_to(staging)
            for path in paths
            if path.is_relative_to(staging)
        ]

    def export_experiment(
        self,
        experiment_id: str,
        output: str | Path,
        *,
        analysis_build: str | Path | None = None,
    ) -> list[Path]:
        """Export one experiment's cells as stacked analysis tables.

        Each run bundle holds one cell, so a comparison across conditions began
        by stacking four bundles by hand. This writes one table per declared
        dataset with every cell's rows (each carrying its run, condition, factor
        levels and replication), the stacked outcomes, and ``experiment.json``
        saying which runs went in and how each ended -- a run that stopped short
        is listed as such, not left out. Published atomically, never over an
        existing destination.
        """
        runs = [
            run
            for run in self.persistence.list_runs()
            if run.get("experiment_id") == experiment_id
            and run.get("id") != experiment_id
            and (run.get("build") or run.get("build_path"))
        ]
        if not runs:
            raise ValueError(
                f"EXPORT_EXPERIMENT_EMPTY: experiment '{experiment_id}' has no runs with a build"
            )
        builds = {str(run.get("build") or run.get("build_path")) for run in runs}
        if len(builds) != 1:
            raise ValueError(
                f"EXPORT_EXPERIMENT_MIXED: experiment '{experiment_id}' ran {len(builds)} "
                "different builds; their tables do not share one definition"
            )
        build_path = self.resolve_path(builds.pop())
        if analysis_build is not None:
            build_path = self._analysis_build(build_path, analysis_build)
        processes = json.loads((build_path / "processes.json").read_text())
        purge = self._retention_purges_raw(processes)
        stacked: dict[str, list[dict[str, Any]]] = {}
        outcome_rows: list[dict[str, Any]] = []
        summary: list[dict[str, Any]] = []
        for run in sorted(runs, key=lambda item: str(item["id"])):
            run_id = str(run["id"])
            datasets: dict[str, list[dict[str, Any]]] = {}
            outcomes = self.evaluate_outcomes(
                run_id, datasets_out=datasets, analysis_build=analysis_build
            )
            cell = _cell_columns(run_id, run)
            outcome_rows.extend({**cell, **row} for row in outcomes)
            for name, rows in datasets.items():
                stacked.setdefault(name, []).extend(rows)
            executions = run.get("executions") or []
            summary.append(
                {
                    **cell,
                    "status": run.get("status"),
                    "complete": run.get("status") == "completed"
                    and not any(item.get("stopped_by") for item in executions),
                    "stopped_by": [
                        item.get("stopped_by") for item in executions if item.get("stopped_by")
                    ],
                    "resumed": any(item.get("resumed_from_status") for item in executions),
                    "build_hash": (run.get("manifest") or {}).get("build_hash"),
                }
            )
        if purge:
            outcome_rows = GenesisService._redact_raw_responses(outcome_rows)
            stacked = {
                name: GenesisService._redact_raw_responses(rows) for name, rows in stacked.items()
            }
        destination = self.resolve_path(output).resolve()
        if destination.exists():
            raise ValueError(
                f"EXPORT_DESTINATION: refuses to overwrite existing destination {destination}"
            )
        staging = stage_bundle(destination)
        try:
            paths = self._write_datasets(staging / "datasets", stacked, build_path)
            if outcome_rows:
                safe = _parquet_safe(outcome_rows)
                paths.append(AnalysisExporter().export_csv(safe, staging / "outcomes.csv"))
            (staging / "outcomes.json").write_text(
                json.dumps(outcome_rows, indent=2, sort_keys=True, default=str) + "\n"
            )
            experiment: dict[str, Any] = {
                "id": experiment_id,
                "runs": summary,
                # Which outcome plan the tables were built from, when it is not
                # the one the runs were compiled with.
                "analysis_build": str(build_path) if analysis_build is not None else None,
            }
            try:
                experiment.update(self.persistence.get_experiment(experiment_id))
            except KeyError:
                pass
            (staging / "experiment.json").write_text(
                json.dumps(experiment, indent=2, sort_keys=True, default=str) + "\n"
            )
            files = [path for path in staging.rglob("*") if path.is_file()]
            integrity = {path.relative_to(staging).as_posix(): _file_digest(path) for path in files}
            (staging / "integrity.json").write_text(
                json.dumps(integrity, indent=2, sort_keys=True) + "\n"
            )
            publish_bundle(staging, destination)
        except Exception:
            shutil.rmtree(staging, ignore_errors=True)
            raise
        return sorted(path for path in destination.rglob("*") if path.is_file())

    def _methods_report(self, run: Mapping[str, Any]) -> dict[str, Any]:
        """How a run's results were produced, from what the run already recorded.

        Holds no endpoint, key or raw response, so retention purges need no redaction.
        """
        manifest = run.get("manifest") or {}
        resolved = manifest.get("resolved_profiles") or {}
        counts: dict[str, dict[str, int]] = {}
        for event in self.trace_run(str(run["id"]), evidence=False):
            kind = {
                "process_completed": "completed",
                "process_failed": "failed",
                "process_skipped": "skipped",
            }.get(str(event.get("kind")))
            if kind is None:
                continue
            row = counts.setdefault(
                str(event.get("process_id")),
                dict.fromkeys(("completed", "failed", "skipped", "fallback", "repaired"), 0),
            )
            row[kind] += 1
            metadata = event.get("metadata") or {}
            if kind == "completed" and metadata.get("fallback"):
                row["fallback"] += 1
            if (metadata.get("repair_count") or 0) > 0:
                row["repaired"] += 1
        executions = run.get("executions") or []
        build_ref = run.get("build") or run.get("build_path")
        build_path = self.resolve_path(build_ref) if build_ref else None
        # ``genesis.methods_summary`` imports this module, so it cannot be read
        # at module level; the summary itself never raises and reads no code.
        from genesis.methods_summary import odd_summary

        return {
            "run_id": run["id"],
            "engine": "genesis-local",
            "study_id": manifest.get("study_id") or run.get("study_id"),
            "build_hash": manifest.get("build_hash"),
            "genesis_version": manifest.get("genesis_version"),
            "condition": {
                "id": run.get("condition_id"),
                "factors": (run.get("condition") or {}).get("factors", {}),
            },
            "replication": run.get("replication"),
            "seeds": manifest.get("seeds"),
            "models": {
                str(profile): {
                    "model": model,
                    "parameters": (resolved.get(profile) or {}).get("parameters", {}),
                }
                for profile, model in (manifest.get("model_versions") or {}).items()
            },
            "processes": counts,
            "stopped_by": [item["stopped_by"] for item in executions if item.get("stopped_by")],
            "pauses": [item["paused_by"] for item in executions if item.get("paused_by")],
            "odd": odd_summary(run, build_path),
            "package_provenance": self._package_provenance_with_approved_stages(run),
        }

    def _package_provenance_with_approved_stages(self, run: Mapping[str, Any]) -> dict[str, Any]:
        """The run's frozen package label plus the stages the workspace approved.

        The label is the one the run manifest froze, copied key for key, or the
        missing-record label when the manifest holds no mapping. The approved
        stages are read from the workspace's current session store, which the
        run does not freeze, so a stage reopened after the run shows its current
        status. A label that names no ``sessions`` list, and a session the store
        cannot return, states ``"unknown"`` rather than guessing. Nothing here
        writes to the store or the run.
        """
        manifest = run.get("manifest")
        frozen = manifest.get("package_provenance") if isinstance(manifest, Mapping) else None
        label = (
            dict(frozen)
            if isinstance(frozen, Mapping)
            else {"imported_without_elicitation_record": "unknown"}
        )
        sessions = label.get("sessions")
        if not isinstance(sessions, list):
            return {**label, "approved_stages": "unknown"}
        approved_stages: dict[str, Any] = {}
        for session_id in sessions:
            try:
                session = self._elicitation_store.get(str(session_id))
            except Exception:
                # A store read can fail for reasons other than a missing session
                # (unreadable file, stale schema); any of them means unknown.
                approved_stages[str(session_id)] = "unknown"
                continue
            approved_stages[str(session_id)] = [
                {"stage": stage_id, "accepted_revision": progress.accepted_revision}
                for stage_id, progress in session.stages.items()
                if progress.status == "approved"
            ]
        return {**label, "approved_stages": approved_stages}

    def _write_bundle(self, run_id: str, destination: Path, *, mode: str) -> list[Path]:
        """Write all bundle members for one run into a prepared directory."""
        run = self.get_run(run_id)
        datasets: dict[str, list[dict[str, Any]]] = {}
        outcomes = self.evaluate_outcomes(run_id, datasets_out=datasets)
        retention_build = run.get("build") or run.get("build_path")
        if retention_build:
            processes_file = self.resolve_path(retention_build) / "processes.json"
            if processes_file.is_file() and self._retention_purges_raw(
                json.loads(processes_file.read_text())
            ):
                # Outcomes are computed from full evidence, so the raw-response
                # fields redacted from events and artifacts are redacted here too.
                outcomes = GenesisService._redact_raw_responses(outcomes)
                datasets = {
                    name: GenesisService._redact_raw_responses(rows)
                    for name, rows in datasets.items()
                }
        replay_lineage: dict[str, Any]
        if run.get("replay_of"):
            replay_lineage = {
                "source_run_id": run["replay_of"],
                "root_source_run_id": self._root_source_run_id(run),
                "mode": run.get("replay_mode"),
                "boundary": run.get("replay_boundary"),
                "justification": run.get("replay_justification"),
                "overrides": run.get("replay_overrides"),
            }
        else:
            # An imported run carries the lineage its bundle recorded under
            # manifest.origin.replay_lineage, without a local replay_of. Write
            # it back unchanged so a chain of imports keeps naming the ancestor.
            stored_origin = (run.get("manifest") or {}).get("origin")
            stored_lineage = (
                stored_origin.get("replay_lineage") if isinstance(stored_origin, Mapping) else None
            )
            replay_lineage = dict(stored_lineage) if isinstance(stored_lineage, Mapping) else {}
        result_paths = AnalysisExporter().export_bundle(
            outcomes,
            destination,
            methods=self._methods_report(run),
            replay_lineage=replay_lineage,
        )
        output_paths = list(result_paths)
        imported_tables = run.get("imported_datasets")
        if isinstance(imported_tables, Mapping):
            # evaluate_outcomes returns the imported snapshot and does not rebuild
            # tables, so a re-export used to omit them. The second bundle then
            # verified, because it hashes whatever it wrote.
            output_paths.extend(
                self._write_imported_datasets(destination / "datasets", imported_tables)
            )
        elif datasets and (run.get("build") or run.get("build_path")):
            output_paths.extend(
                self._write_datasets(
                    destination / "datasets",
                    datasets,
                    self.resolve_path(str(run.get("build") or run.get("build_path"))),
                )
            )
        extras: dict[str, str] = {
            # The status rides in the manifest file so an import can restore it.
            "run_manifest.json": json.dumps(
                {**(run.get("manifest") or {}), "status": run.get("status", "completed")},
                indent=2,
                sort_keys=True,
            )
        }
        # How the run actually went, as distinct from how it was configured.
        # The manifest is frozen before execution, so a run stopped early by its
        # event cap can only say so here -- and a bundle that omitted it let a
        # truncated run be read as a complete one.
        executions = run.get("executions")
        if executions:
            extras["run_execution.json"] = json.dumps(executions, indent=2, sort_keys=True)
        # An accepted reading of the build is evidence -- it is pinned to a
        # build hash and a model profile precisely so it can be cited -- and it
        # travelled nowhere, so the bundle carried no record that anyone had
        # read the package back.
        build_for_readback = run.get("build") or run.get("build_path")
        if build_for_readback:
            reading = self.resolve_path(build_for_readback) / "readback.json"
            if reading.is_file():
                extras["readback.json"] = reading.read_text()
        build_ref = run.get("build") or run.get("build_path")
        build_path: Path | None = None
        processes: list[Mapping[str, Any]] = []
        package_closure_digest = ""
        build_digest = ""
        has_closure = False
        has_build = False
        if build_ref:
            build_path = self.resolve_path(build_ref)
            has_build = True
            processes = json.loads((build_path / "processes.json").read_text())
            if mode == ExportMode.REPRODUCIBILITY:
                # A reproducibility bundle must carry the verified
                # execution prerequisites, not just metadata. Capabilities
                # that claim reexecution/replay are only true when these
                # files are actually present in the bundle.
                for name in (
                    "processes.json",
                    "process_graph.json",
                    "context_policies.json",
                    "state_model.json",
                    "artifact_catalog.json",
                    "outcome_plan.json",
                    "theory_execution_plan.json",
                ):
                    source_file = build_path / name
                    if source_file.is_file():
                        extras[name] = source_file.read_text()
                # The live executors are rebuilt from these files, so a
                # reproducibility bundle must carry them too — otherwise the
                # restored build cannot re-execute generative/evaluator
                # processes (partial/branch replay on an import would fail).
                for name in (
                    "model_profiles.json",
                    "prompt_templates.json",
                    "initialization.json",
                    "schemas.json",
                ):
                    source_file = build_path / name
                    if source_file.is_file():
                        extras[name] = source_file.read_text()
            for name in (
                "build_manifest.json",
                "validation_report.json",
                "protocol.json",
                "data_manifest.json",
            ):
                source_file = build_path / name
                if source_file.is_file():
                    extras[name] = source_file.read_text()
            build_manifest = json.loads((build_path / "build_manifest.json").read_text())
            build_digest = str(build_manifest.get("build_hash", ""))
            package_closure_digest = str(build_manifest.get("package_closure_digest", ""))
            # Run-pinned package closure (EVD-002): copy original bytes from the
            # build's immutable closure directory, never from the editable package.
            closure_path = build_path / "package_closure.json"
            closure_dir = build_path / "closure"
            if closure_path.is_file() and closure_dir.is_dir():
                has_closure = True
                extras["package_closure.json"] = closure_path.read_text()
                closure_manifest = json.loads(closure_path.read_text())
                for asset in closure_manifest["assets"]:
                    relative = Path(str(asset["path"]))
                    source_asset = closure_dir / relative
                    if not source_asset.is_file():
                        raise ValueError(
                            f"EXPORT_CLOSURE: run-pinned closure asset missing: {relative}"
                        )
                    target = destination / "package" / relative
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(source_asset, target)
            event_rows = self.trace_run(run_id)
            artifact_rows = self.artifacts_for_run(run_id)
            if self._retention_purges_raw(processes):
                event_rows = GenesisService._redact_raw_responses(event_rows)
                artifact_rows = GenesisService._redact_raw_responses(artifact_rows)
            extras["events.json"] = json.dumps(event_rows, indent=2, default=str)
            output_paths.append(
                AnalysisExporter.rows_to_parquet(
                    _parquet_safe(event_rows), destination / "events.parquet"
                )
            )
            extras["artifacts.json"] = json.dumps(artifact_rows, indent=2, default=str)
            output_paths.append(
                AnalysisExporter.rows_to_parquet(
                    # The payload's own fields, without the provider exchange
                    # (in artifacts.json): dropping the payload whole left only
                    # an id, a media type and a size, and none of the values.
                    _parquet_safe(
                        [
                            {
                                **{key: value for key, value in row.items() if key != "payload"},
                                **{
                                    key: value
                                    for key, value in (
                                        row["payload"]
                                        if isinstance(row.get("payload"), dict)
                                        else {}
                                    ).items()
                                    if key not in self._EVIDENCE_ONLY_ARTIFACT_FIELDS
                                    and key not in row
                                },
                            }
                            for row in artifact_rows
                        ]
                    ),
                    destination / "artifacts.parquet",
                )
            )
            # NOTE: raw cumulative state snapshots are intentionally NOT exported
            # as JSON (hundreds of MB); the compact parquet projection is kept.
            # STH-003: stream the projection; the full history is quadratic in
            # population x horizon and must never be resident at once.
            output_paths.append(
                AnalysisExporter.stream_rows_to_parquet(
                    lambda: (
                        _parquet_safe([{**snapshot, "state_version": version}])[0]
                        for version, snapshot in self.persistence.iter_state_history(run_id)
                    ),
                    destination / "states.parquet",
                )
            )
        else:
            # Exploration imports have retained traces but no executable build.
            extras["events.json"] = json.dumps(self.trace_run(run_id), indent=2, default=str)
            extras["artifacts.json"] = json.dumps(
                self.artifacts_for_run(run_id), indent=2, default=str
            )
        # Reproducibility requires the full pinned inputs (EVD-T04); never
        # silently downgrade a requested full export.
        if mode == ExportMode.REPRODUCIBILITY:
            missing = []
            if not has_build:
                missing.append("build")
            if not has_closure:
                missing.append("package_closure")
            run_manifest = run.get("manifest") or {}
            if not (run_manifest.get("execution") or {}).get("package_digest"):
                missing.append("execution_manifest")
            if missing:
                raise ValueError(
                    "REPRODUCIBILITY_EXPORT_INCOMPLETE: missing required inputs: "
                    + ", ".join(missing)
                    + "; choose exploration export instead"
                )
        for name, content in extras.items():
            target = destination / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content)
            output_paths.append(target)
        # The code record and the outside copies, for the reproducibility export
        # only: an exploration bundle carries no executable build, so it carries
        # no code. Built from the run's own executor_code once, and the omissions
        # and the capability are derived from this one list.
        executor_code_record: dict[str, dict[str, Any]] = {}
        if mode == ExportMode.REPRODUCIBILITY:
            executor_code_record = _bundle_executor_code_record(
                run.get("manifest") or {}, destination, build_path
            )
        # Legacy integrity manifest preserved for backward-compatible importers.
        files = [
            path
            for path in destination.rglob("*")
            if path.is_file() and path.name not in {"integrity.json", "bundle_manifest.json"}
        ]
        # Chunked so a streamed file is not reloaded whole just to hash it.
        integrity = {path.relative_to(destination).as_posix(): _file_digest(path) for path in files}
        integrity_path = destination / "integrity.json"
        integrity_path.write_text(json.dumps(integrity, indent=2, sort_keys=True) + "\n")
        output_paths.append(integrity_path)
        # Machine-readable capability evaluation + bundle manifest (EVD-001).
        manifest = run.get("manifest") or {}
        execution = manifest.get("execution") or {}
        scientific_digest = str(manifest.get("scientific_config_digest", ""))
        # Capabilities must reflect what this *bundle actually contains*.
        # Executable build files are only bundled in reproducibility mode;
        # recorded-output availability depends on retained artifacts, not on
        # whether processes were declared.
        has_executable_build = bool(
            extras.get("processes.json")
            and extras.get("context_policies.json")
            and extras.get("state_model.json")
            and extras.get("artifact_catalog.json")
        )
        retained_records = bool(self._recorded_process_outputs(run_id, ()) if build_ref else False)
        if mode == ExportMode.REPRODUCIBILITY:
            # Carried code, package or outside, is loadable by the recipient:
            # import restores an outside copy and a replay loads it. Only a
            # missing entry withholds reexecute, and it names the process.
            missing_code = sorted(
                process_id
                for process_id, entry in executor_code_record.items()
                if entry.get("status") == "missing"
            )
            has_executor_code = True
        else:
            missing_code = []
            has_executor_code = not manifest.get("executor_code")
        missing_omissions = [
            f"study code for process '{process_id}' ({entry.get('reference')}) "
            f"is not carried: {entry.get('reason')}"
            for process_id, entry in executor_code_record.items()
            if entry.get("status") == "missing"
        ]
        capabilities = evaluate_capabilities(
            has_build=has_executable_build,
            has_closure=has_closure,
            has_recorded_outputs=retained_records,
            has_checkpoint_evidence=False,
            has_outcomes=bool(outcomes),
            has_executor_code=has_executor_code,
            executor_code_missing=missing_code,
        )
        source_run_id = str(manifest.get("run_id", run_id))
        bundle_manifest_path = write_bundle_manifest(
            destination,
            export_mode=mode,
            run_id=run_id,
            source_run_id=source_run_id,
            local_import_id=None if run_id == source_run_id else run_id,
            package_digest=str(execution.get("package_digest", package_closure_digest)),
            build_digest=str(execution.get("build_digest", build_digest)),
            scientific_config_digest=scientific_digest,
            capabilities=capabilities,
            omissions=[
                "raw cumulative state snapshots",
                "provider response bodies when retention purges them",
                *missing_omissions,
            ],
            retention_policy=self._export_retention(run, processes),
            executor_code=executor_code_record,
        )
        output_paths.append(bundle_manifest_path)
        return output_paths

    def list_builds(self) -> list[dict[str, Any]]:
        recorded = self.persistence.list_study_builds()
        if recorded:
            return [
                {
                    "build_hash": build["build_hash"],
                    "study_id": build["study_id"],
                    "compiler_version": build["compiler_version"],
                    "path": str(build.get("path", "")),
                }
                for build in recorded
            ]
        root = self.workspace / "builds"
        builds = []
        for directory in sorted(root.glob("*")):
            if not directory.is_dir():
                continue
            manifest_path = directory / "build_manifest.json"
            if not manifest_path.is_file():
                continue
            try:
                manifest = json.loads(manifest_path.read_text())
            except json.JSONDecodeError:
                continue
            builds.append(
                {
                    "build_hash": manifest.get("build_hash"),
                    "study_id": manifest.get("study_id"),
                    "compiler_version": manifest.get("compiler_version"),
                    "path": str(directory),
                }
            )
        return builds

    def list_traces(self, run_id: str) -> list[dict[str, Any]]:
        """The traces a run's build declares."""
        plan = self._run_outcome_plan(run_id)
        return [
            {
                "id": str(trace.get("id", "")),
                "title": trace.get("title"),
                "seed_dataset": str((trace.get("seed") or {}).get("dataset", "")),
            }
            for trace in plan.get("traces", [])
            if isinstance(trace, Mapping) and trace.get("id")
        ]

    def _run_outcome_plan(self, run_id: str) -> dict[str, Any]:
        run = self.get_run(run_id)
        build_ref = run.get("build") or run.get("build_path")
        if not build_ref:
            return {"datasets": [], "outcomes": [], "traces": []}
        return compile_outcome_plan(self.resolve_path(build_ref))

    def natural_trace(
        self,
        run_id: str,
        trace: str | None = None,
        event: str | None = None,
        actor: str | None = None,
        phase: int | None = None,
        depth: int | None = None,
        max_steps: int | None = None,
    ) -> dict[str, Any]:
        """One causal chain from a run, as declared or as asked for.

        Traversal follows the causal parents and artifact lineage every run
        records, so it needs no knowledge of a study's processes or state
        fields. Only the starting point differs:

        * ``event`` walks from any recorded event — no declaration required;
        * ``actor`` walks from that actor's earliest recorded invocation
          (optionally within ``phase``);
        * ``trace`` uses a trace the package declares, whose seed is a row of a
          declared outcome dataset;
        * with none of them, the package's single declared trace is used, and a
          package declaring none (or several) is told what to pass.
        """
        events = self.trace_run(run_id, evidence=False)
        artifacts = self.artifacts_for_run(run_id, evidence=False)
        labels: dict[str, str] = {}
        bounded = depth
        cap = max_steps
        if event:
            seed, rule = str(event), f"event (event={event})"
        elif actor:
            candidates = [
                item
                for item in events
                if actor in [str(a) for a in (item.get("actors") or ())]
                and (phase is None or int(item.get("phase", 0)) == int(phase))
            ]
            if not candidates:
                where = "" if phase is None else f" at phase {phase}"
                raise ValueError(
                    f"ACTOR_TRACE_NOT_FOUND: no recorded invocation for actor '{actor}'{where}"
                )
            candidates.sort(key=lambda item: (item.get("phase", 0), item.get("commit_order", 0)))
            seed = str(candidates[0]["event_id"])
            rule = f"actor (actor={actor}" + ("" if phase is None else f", phase={phase}") + ")"
        else:
            declared = [
                item
                for item in self._run_outcome_plan(run_id).get("traces", [])
                if isinstance(item, Mapping) and item.get("id")
            ]
            available = [str(item["id"]) for item in declared]
            if trace:
                chosen = next((item for item in declared if str(item["id"]) == trace), None)
                if chosen is None:
                    raise ValueError(
                        f"TRACE_NOT_DECLARED: run '{run_id}' declares no trace '{trace}'; "
                        f"declared traces are {available}"
                    )
            elif len(declared) == 1:
                chosen = declared[0]
            else:
                detail = (
                    "its package declares no trace"
                    if not declared
                    else f"its package declares several traces {available}"
                )
                raise ValueError(
                    f"TRACE_SELECTION_REQUIRED: {detail}; pass trace=, event= or actor= "
                    "to choose a starting point"
                )
            seed_spec = chosen.get("seed") or {}
            rows = self._dataset_rows(run_id, str(seed_spec.get("dataset", "")))
            seed = resolve_seed(
                rows,
                order_by=tuple(seed_spec.get("order_by") or ("phase", "commit_order")),
                select=str(seed_spec.get("select", "first")),
            )
            labels = {str(k): str(v) for k, v in (chosen.get("labels") or {}).items()}
            bounded = depth if depth is not None else int(chosen.get("depth", DEFAULT_DEPTH))
            if cap is None:
                cap = int(chosen.get("max_steps", DEFAULT_MAX_STEPS))
            rule = f"declared trace ({chosen['id']})"
        steps, coverage = build_chain(
            events,
            artifacts,
            seed,
            labels=labels,
            depth=bounded if bounded is not None else DEFAULT_DEPTH,
            max_steps=cap if cap is not None else DEFAULT_MAX_STEPS,
        )
        seed_step = next((item for item in steps if item["relation"] == "seed"), {})
        return {
            "run_id": run_id,
            "selection_rule": rule,
            "seed_event": seed,
            "coverage": coverage,
            "illustration": {
                "actors": seed_step.get("actors", []),
                "phase": seed_step.get("phase"),
                "steps": steps,
            },
        }

    def _round_annotated_state(
        self,
        run_id: str,
        run: Mapping[str, Any],
        event_rows: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Every round's snapshot as a list. Prefer the iterator where possible."""
        return list(self._iter_round_annotated_state(run_id, run, event_rows))

    def _iter_round_annotated_state(
        self,
        run_id: str,
        run: Mapping[str, Any],
        event_rows: list[dict[str, Any]],
    ) -> Iterator[dict[str, Any]]:
        """Committed state snapshots annotated with the round that produced them.

        One preparation shared by every consumer of state evidence. Outcome
        evaluation and trace seeding must see the same rows: preparing them
        separately let a ``each_completed_round`` dataset return one row per
        state commit on one path and one row per completed round on the other.

        Each snapshot carries the protocol phase of the event that committed
        it, so ``each_completed_round`` selects the final snapshot of a round
        rather than one per process invocation. A phase counts as a
        COMPLETED round only when nothing in it failed or was left active, and
        an interrupted frontier is not proof of completion.
        """
        version_phase: dict[int, int] = {}
        for event in event_rows:
            version = event.get("state_version")
            phase = event.get("phase")
            if isinstance(version, int) and isinstance(phase, int):
                version_phase[version] = phase
        if not version_phase and event_rows:
            # Events recorded before `state_version` was added to the event
            # payload carry no mapping. Each commit writes exactly one state
            # version in the same transaction, numbered from 1 in commit order,
            # so the Nth event is version N. Applied only when the counts match
            # exactly, so a partial or interleaved history is never guessed at.
            # Only the version numbers matter here; reading every snapshot to
            # count them decoded and deep-copied the whole history.
            versions = self.persistence.state_versions(run_id)
            if versions == list(range(1, len(event_rows) + 1)):
                ordered = sorted(event_rows, key=lambda row: row.get("commit_order", 0))
                for version, event in zip(versions, ordered, strict=True):
                    phase = event.get("phase")
                    if isinstance(phase, int):
                        version_phase[version] = phase
        latest_attempts: dict[str, dict[str, Any]] = {}
        for event in sorted(event_rows, key=lambda row: row.get("commit_order", 0)):
            invocation = str(event.get("invocation_id") or event.get("event_id"))
            latest_attempts[invocation] = event
        failed_or_active_phases = {
            int(event.get("phase", 0))
            for event in latest_attempts.values()
            if event.get("kind") in {"process_failed", "process_active"}
        }
        executions = run.get("executions")
        latest_reason = (
            executions[-1].get("failed_by")
            if isinstance(executions, list) and executions and isinstance(executions[-1], Mapping)
            else None
        )
        settled_after_completion = (
            isinstance(latest_reason, Mapping)
            and latest_reason.get("kind") == _REPLAY_RESULT_MISMATCH
        )
        if run.get("status") != "completed" and version_phase and not settled_after_completion:
            # A full replay child failed because its result was mismatched, not
            # because a round was interrupted: its work completed and its final
            # round is evidence a completed settlement of the same child kept
            # (Issue #339, criterion 11).
            failed_or_active_phases.add(max(version_phase.values()))

        # STH-002: keep only the FINAL snapshot of each round while iterating.
        # `each_completed_round` collapses to exactly this downstream, so
        # materialising one row per state commit first costs memory quadratic in
        # population x horizon to produce a result of size O(rounds).
        def marker_for(version: int) -> Any:
            phase = version_phase.get(version)
            return (
                _INCOMPLETE_ROUND
                if phase is not None and phase in failed_or_active_phases
                else phase
            )

        def key_for(version: int, marker: Any) -> Any:
            # An unannotated row has no round identity and is its own group, so
            # it is keyed by version to preserve the previous behaviour.
            return marker if marker is not None else ("_unkeyed", version)

        # Which version wins each round is decided from the annotations alone,
        # so the snapshots themselves are read once and only the winners are
        # held. The result is O(rounds) rows either way; what changes is whether
        # every round's snapshot is resident to produce them.
        versions = self.persistence.state_versions(run_id)
        winner: dict[Any, int] = {}
        for version in versions:
            winner[key_for(version, marker_for(version))] = version
        # Rows come back in first-appearance order of the round key. When the
        # winning versions already ascend in that same order -- an ordinary run,
        # where rounds do not interleave -- the snapshots can be emitted as they
        # arrive and none needs to be held.
        emitted_in_version_order = list(winner.values()) == sorted(winner.values())
        wanted = {version: key for key, version in winner.items()}

        def annotate(version: int, snapshot: Mapping[str, Any]) -> dict[str, Any]:
            row = dict(snapshot)
            row["state_version"] = version
            row["_round"] = marker_for(version)
            return row

        if emitted_in_version_order:
            for version, snapshot in self.persistence.iter_state_history(run_id):
                if version in wanted:
                    yield annotate(version, snapshot)
            return
        held: dict[Any, dict[str, Any]] = {}
        for version, snapshot in self.persistence.iter_state_history(run_id):
            if version in wanted:
                held[wanted[version]] = annotate(version, snapshot)
        for key in winner:
            if key in held:
                yield held[key]

    def _dataset_rows(self, run_id: str, dataset_id: str) -> list[dict[str, Any]]:
        """Materialize one declared dataset from a run's retained evidence."""
        if not dataset_id:
            raise ValueError("TRACE_SEED_UNKNOWN: the declared trace names no seed dataset")
        plan = self._run_outcome_plan(run_id)
        if not any(
            isinstance(item, Mapping) and str(item.get("id", "")) == dataset_id
            for item in plan.get("datasets", [])
        ):
            raise ValueError(f"TRACE_SEED_UNKNOWN: no declared dataset '{dataset_id}'")
        # The same plan-aware projection outcome evaluation uses, so a trace
        # seeded from a dataset sees exactly the rows its outcome saw.
        event_drop, artifact_drop = self._unused_evidence_fields(plan)
        event_rows = self.trace_run(run_id, evidence=True, drop=event_drop)
        sources = {
            "events": event_rows,
            "artifacts": self.artifacts_for_run(run_id, evidence=True, drop=artifact_drop),
            "state": self._round_annotated_state(run_id, self.get_run(run_id), event_rows),
        }
        return materialize_datasets(plan, sources).get(dataset_id, [])

    def import_run(
        self,
        source: str | Path,
        run_id: str | None = None,
        *,
        size_limit_bytes: int = 2 * 1024 * 1024 * 1024,
    ) -> dict[str, Any]:
        # All registry rows commit together; a rejected bundle leaves no run.
        with self.persistence._lock:
            try:
                with self.persistence._write_unit("import_run"):
                    result = self._import_run(source, run_id, size_limit_bytes=size_limit_bytes)
                self._import_build_dir = None
                return result
            except Exception:
                build_dir = getattr(self, "_import_build_dir", None)
                self._import_build_dir = None
                if isinstance(build_dir, Path) and build_dir.is_dir():
                    shutil.rmtree(build_dir, ignore_errors=True)
                raise

    def _import_run(
        self,
        source: str | Path,
        run_id: str | None = None,
        *,
        size_limit_bytes: int = 2 * 1024 * 1024 * 1024,
    ) -> dict[str, Any]:
        """Import an exported run bundle (see export_run) for exploration.

        Restores the run row, events, and artifacts from the bundle's
        run_manifest.json / events.json / artifacts.json (integrity-verified)
        so trace explorer, outcome evaluation, and export views can inspect
        runs executed elsewhere. Imported runs are exploration copies: replay
        machinery is not reconstructed.
        """
        import hashlib
        import sqlite3

        try:
            source_path = self.resolve_path(source)
        except ValueError as exc:
            # Import is the one path operation whose caller can fix a containment
            # refusal by moving the bundle; saying so here keeps the API and CLI
            # message the same without changing resolve_path for export.
            if not str(exc).startswith("WORKSPACE_CONTAINMENT:"):
                raise
            raise ValueError(
                f"WORKSPACE_CONTAINMENT: path escapes workspace: {source}. "
                "Copy the bundle into the workspace and import it from there."
            ) from None
        if not source_path.is_dir():
            raise ValueError("IMPORT_SOURCE: source must be a bundle directory")
        for required in ("run_manifest.json", "events.json", "artifacts.json"):
            if not (source_path / required).is_file():
                raise ValueError(f"IMPORT_RUN: bundle missing {required}")
        # EVD preflight: verify the bundle manifest member digests and reject
        # unsafe/duplicate normalized paths before publishing anything.
        bundle_manifest = verify_bundle_manifest_and_size(
            source_path, size_limit_bytes=size_limit_bytes
        )
        integrity_path = source_path / "integrity.json"
        if integrity_path.is_file() and bundle_manifest is None:
            refuse_bundle_links(source_path, "IMPORT_INTEGRITY")
            try:
                manifest = json.loads(integrity_path.read_text())
            except json.JSONDecodeError as exc:
                raise ValueError("IMPORT_INTEGRITY: bundle integrity manifest is invalid") from exc
            # The legacy path must apply the same protections as the modern
            # bundle manifest — required-file coverage, contained relative
            # paths, actual member sizes and the size limit. An empty or
            # incomplete integrity manifest must not bypass these checks.
            if not isinstance(manifest, dict):
                raise ValueError("IMPORT_INTEGRITY: bundle integrity manifest is invalid")
            total = 0
            seen: set[str] = set()
            for relative, digest in manifest.items():
                if not _is_contained_relative(str(relative)):
                    raise ValueError(f"IMPORT_INTEGRITY: unsafe member path '{relative}'")
                if relative in seen:
                    raise ValueError(f"IMPORT_INTEGRITY: duplicate member path '{relative}'")
                seen.add(relative)
                asset = source_path / relative
                if not asset.is_file() or has_symlink(source_path, Path(str(relative))):
                    raise ValueError(f"IMPORT_INTEGRITY: bundle member '{relative}' is missing")
                total += asset.stat().st_size
                actual = hashlib.sha256(asset.read_bytes()).hexdigest()
                if actual != digest:
                    raise ValueError(
                        f"IMPORT_INTEGRITY: bundle member '{relative}' fails its digest"
                    )
            present = {
                path.relative_to(source_path).as_posix()
                for path in source_path.rglob("*")
                if path.is_file() and path.name != "integrity.json"
            }
            unlisted = sorted(present - seen)
            if unlisted:
                raise ValueError(
                    "IMPORT_INTEGRITY: incomplete member coverage; unlisted files: "
                    + ", ".join(unlisted[:10])
                )
            if total > size_limit_bytes:
                raise ValueError(f"IMPORT_SIZE: bundle exceeds {size_limit_bytes} bytes")
        # A bundle with NEITHER a modern bundle_manifest.json NOR the
        # legacy integrity.json offers no supported membership/integrity
        # contract to verify. Such a bundle is not a product of this exporter;
        # requiring a supported manifest closes the gap where removing both
        # manifests bypassed all integrity and size enforcement.
        if bundle_manifest is None and not integrity_path.is_file():
            raise ValueError(
                "IMPORT_MANIFEST_REQUIRED: bundle has neither bundle_manifest.json "
                "nor integrity.json; refusing to import an unsupported unverified "
                "bundle (no member coverage, containment, digest or size checks "
                "could run)"
            )
        try:
            run_manifest = json.loads((source_path / "run_manifest.json").read_text())
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            raise ValueError("IMPORT_RUN: run_manifest.json is not valid JSON") from exc
        if not isinstance(run_manifest, dict):
            raise ValueError("IMPORT_RUN: run_manifest.json must be an object")
        # The code record, when the bundle has one, must describe the same study
        # code the run manifest names, and each carried copy must be the code the
        # run ran. A bundle without the record is an older bundle and imports as
        # it always did.
        if bundle_manifest is not None:
            _validate_bundle_executor_code(bundle_manifest, run_manifest, source_path)
        # The bundle's replay_lineage.json is the one source of the lineage. A
        # missing member is an older bundle that is not known to be a replay
        # child, so it behaves as before. A member that is not an object is
        # refused rather than stored as a lineage.
        recorded_lineage: dict[str, Any] = {}
        lineage_path = source_path / "replay_lineage.json"
        if lineage_path.is_file():
            try:
                lineage = json.loads(lineage_path.read_text())
            except (OSError, UnicodeError, json.JSONDecodeError) as exc:
                raise ValueError("IMPORT_RUN: replay_lineage.json is not valid JSON") from exc
            if not isinstance(lineage, dict):
                raise ValueError("IMPORT_RUN: replay_lineage.json must be an object")
            recorded_lineage = lineage
        # The bundle is outside input: any other status would make a snapshot look resumable.
        if run_manifest.get("status", "completed") not in {"completed", "failed", "cancelled"}:
            raise ValueError(
                f"IMPORT_RUN: run_manifest status {run_manifest.get('status')!r} is not one "
                "of completed, failed, cancelled; an imported run is a finished snapshot"
            )
        # Digests prove the bundle was not corrupted in transit; they cannot
        # show that the manifest is internally consistent. A manifest whose
        # seeds do not derive from the identity it states cannot reconstruct
        # its own run, so it is rejected rather than imported as evidence.
        self.verify_manifest_seeds(run_manifest)
        target_id = run_id or str(run_manifest.get("run_id", ""))
        if not target_id:
            raise ValueError("IMPORT_RUN: run_manifest has no run_id")
        try:
            self.persistence.get_run(target_id)
            raise ValueError(f"ALREADY_EXISTS: run '{target_id}' already imported")
        except KeyError:
            pass
        events = _bundle_records(source_path / "events.json", "events")
        artifacts = _bundle_records(source_path / "artifacts.json", "artifacts")
        outcomes_path = source_path / "outcomes.json"
        outcomes = _bundle_records(outcomes_path, "outcomes") if outcomes_path.exists() else []
        # EVD-003: preserve the original run identity separately from the local
        # import identity; imported outcomes are visibly labelled as snapshots.
        origin = {}
        if bundle_manifest is not None:
            source_run_id = str(bundle_manifest.get("source_run_id", ""))
            if source_run_id:
                origin["source_run_id"] = source_run_id
        imported_status = str(run_manifest.get("status", "completed"))
        imported_manifest = {k: v for k, v in run_manifest.items() if k != "status"}
        recorded_origin = imported_manifest.get("origin")
        imported_origin = dict(recorded_origin) if isinstance(recorded_origin, Mapping) else {}
        # The bundle file is the one source: an empty lineage file drops a
        # replay_lineage the run manifest carries. replay_of stays unset; this
        # records where the run came from, it does not make it a local child.
        imported_origin.pop("replay_lineage", None)
        imported_origin.update(origin)
        if recorded_lineage:
            imported_origin["replay_lineage"] = recorded_lineage
        imported_manifest["origin"] = imported_origin
        imported_manifest["imported_outcomes"] = "snapshot"
        if isinstance(bundle_manifest, Mapping):
            retention = bundle_manifest.get("retention_policy")
            if retention in {"purge_raw_responses", "retain_raw_responses"}:
                run_payload_retention = retention
            else:
                run_payload_retention = None
        else:
            run_payload_retention = None
        # Restore and register the verified executable build when the
        # bundle carries one, so replay/reexecution capabilities are real.
        restored_build, build_restored = self._reconstruct_imported_build(
            source_path, bundle_manifest, target_id
        )
        if build_restored:
            imported_manifest["build_restored"] = True
        run_payload = {
            "id": target_id,
            "manifest": imported_manifest,
            "build": restored_build,
            "imported_outcomes": outcomes,
            # The bundle's analysis tables. evaluate_outcomes returns the
            # imported snapshot and never rebuilds datasets, so without these an
            # imported run answered every dataset with 404 -- data lost across
            # the round trip whose members the bundle manifest digests.
            **self._import_dataset_tables(source_path),
            "study_id": run_manifest.get("study_id", ""),
            "status": imported_status,
            **(
                {"retention_policy": run_payload_retention}
                if run_payload_retention is not None
                else {}
            ),
            # Replay reads these from the run row, not the manifest. The
            # pinned experimental configuration (condition, factors,
            # replication) is lifted here so a replayed import inherits the
            # source treatment instead of rebasing to base/1.
            "condition_id": str(run_manifest.get("condition_id", "base")),
            "replication": int(run_manifest.get("replication", 1)),
            "condition": dict(run_manifest.get("condition") or {}),
        }
        # Direct insert: an imported run reflects a COMPLETED foreign run and
        # does not pass through the created->running lifecycle of local runs.
        encoded = self.persistence._encode_record(run_payload)
        try:
            self.persistence.connection.execute(
                "INSERT INTO runs(run_id, status, version, experiment_id, payload_json) "
                "VALUES (?, ?, ?, ?, ?)",
                (target_id, imported_status, 1, run_manifest.get("experiment_id"), encoded),
            )
        except sqlite3.IntegrityError as exc:
            raise ValueError(f"ALREADY_EXISTS: run '{target_id}' already imported") from exc
        object_root = self.workspace / ".genesis" / "objects"

        def _store(payload_json: str, media_type: str = "application/json") -> str:
            digest = hashlib.sha256(payload_json.encode()).hexdigest()
            (object_root / digest[:2]).mkdir(parents=True, exist_ok=True)
            (object_root / digest[:2] / digest[2:]).write_bytes(payload_json.encode())
            self.persistence._record_object(
                ObjectRef(digest=digest, media_type=media_type, size=len(payload_json.encode()))
            )
            return digest

        # Event and artifact ids are globally unique by design: if any id from
        # this bundle already exists, the run (or an overlapping run) is already
        # present. Import is therefore strictly idempotent and refuses duplicates
        # instead of silently producing an empty trace under a fresh run id.
        burst = [str(e.get("event_id", "")) for e in events[:50] if e.get("event_id")]
        if burst:
            placeholders = ",".join(["?"] * len(burst))
            existing = self.persistence.connection.execute(
                f"SELECT event_id FROM events WHERE event_id IN ({placeholders}) LIMIT 1",
                burst,
            ).fetchone()
            if existing is not None:
                raise ValueError(
                    "ALREADY_EXISTS: event ids from this bundle are already present "
                    "(the run was already imported)"
                )
        for event in events:
            payload_json = json.dumps(event, sort_keys=True, default=str)
            digest = _store(payload_json)
            event_hash = hashlib.sha256(
                f"{event.get('event_id', '')}:{digest}".encode()
            ).hexdigest()
            self.persistence.connection.execute(
                """INSERT INTO events(
                       event_id, run_id, kind, payload_ref, event_hash, commit_hash
                   ) VALUES (?, ?, ?, ?, ?, ?)""",
                (
                    event.get("event_id"),
                    target_id,
                    event.get("kind", "process_completed"),
                    digest,
                    event_hash,
                    event_hash,
                ),
            )
        for artifact in artifacts:
            payload_json = json.dumps(artifact["payload"], sort_keys=True, default=str)
            digest = _store(payload_json, str(artifact.get("media_type", "application/json")))
            self.persistence.connection.execute(
                """INSERT INTO artifacts(artifact_id, run_id, payload_ref)
                   VALUES (?, ?, ?)""",
                (artifact.get("artifact_id"), target_id, digest),
            )
        return {
            "run_id": target_id,
            "status": "imported",
            "events": len(events),
            "artifacts": len(artifacts),
        }

    def import_package(
        self,
        source: str | Path,
        specification_id: str | None = None,
        *,
        size_limit_bytes: int = 100 * 1024 * 1024,
        into_existing: bool = False,
        expected_version: int | None = None,
    ) -> dict[str, Any]:
        """Import a canonical package directory as a new draft (ACC-001).

        Validates the canonical YAML, verifies an integrity manifest when one is
        present, enforces a total size limit, copies all asset directories
        (prompts, schemas, data, extensions and code), and reconstructs the full
        editable form so guided edits never erase imported detail.

        With ``into_existing`` the package becomes the next draft version of an
        existing specification instead of a new one: its section files and asset
        directories are replaced by the package exactly, its earlier snapshots
        are left untouched, and every check and the replacement run before any
        write, inside ``_package_transaction``, so a refusal or failure leaves
        the specification as it was. ``expected_version`` optionally guards the
        replacement against a concurrent edit.
        """
        source_path = self.resolve_path(source)
        if not source_path.is_dir():
            raise ValueError("IMPORT_SOURCE: source must be a package directory")
        loaded = StudyCompiler(source_path, stored=True)._load()  # raises on invalid
        study = loaded["study"]
        spec_id = self._validate_specification_id(specification_id or study.study_id)
        target = self._specification_dir(spec_id)
        exists = target.exists()
        if exists and not into_existing:
            raise ValueError(
                f"ALREADY_EXISTS: specification '{spec_id}' already exists; pass "
                "into_existing=True to the API or --into-existing to the CLI to import "
                "the package as its next draft"
            )
        # Every sibling import path refuses links; this one copied through them, so
        # a package member linked to a file outside the package pulled that
        # file's content into the specification, its builds and their exports.
        members = [source_path / f"{name}.yaml" for name in _PACKAGE_SECTIONS] + [
            path
            for relative in (*_PACKAGE_ASSET_DIRS, "integrity.json")
            for path in (
                [source_path / relative, *(source_path / relative).rglob("*")]
                if (source_path / relative).is_dir()
                else [source_path / relative]
            )
        ]
        linked = sorted(
            path.relative_to(source_path).as_posix() for path in members if path.is_symlink()
        )
        if linked:
            raise ValueError(
                f"IMPORT_LINK: package member '{linked[0]}' is a symbolic link; a package "
                "is imported only from regular files inside it"
            )
        integrity_path = source_path / "integrity.json"
        if integrity_path.is_file():
            try:
                manifest = json.loads(integrity_path.read_text())
            except json.JSONDecodeError as exc:
                raise ValueError("IMPORT_INTEGRITY: package integrity manifest is invalid") from exc
            for relative, digest in manifest.items():
                asset = (source_path / str(relative)).resolve()
                if not asset.is_relative_to(source_path.resolve()) or not asset.is_file():
                    raise ValueError(
                        f"IMPORT_INTEGRITY: package member '{relative}' is not a file inside "
                        "the package"
                    )
                actual = hashlib.sha256(asset.read_bytes()).hexdigest()
                if actual != digest:
                    raise ValueError(
                        f"IMPORT_INTEGRITY: package member '{relative}' fails its digest"
                    )
        total = 0
        for path in source_path.rglob("*"):
            if path.is_file():
                total += path.stat().st_size
        if total > size_limit_bytes:
            raise ValueError(f"IMPORT_LIMIT: package size {total} exceeds limit {size_limit_bytes}")
        # Checked after validation so a re-import refuses in the same order a
        # first import does; either way nothing is written.
        if into_existing and not self._specification_exists(spec_id):
            raise NotFoundError(spec_id)
        if into_existing:
            with self._package_transaction(spec_id):
                return self._reimport_package(
                    loaded, source_path, spec_id, expected_version=expected_version
                )
        # Created here, not inside the try, so only the creator ever cleans up.
        try:
            target.mkdir(parents=True, exist_ok=False)
        except FileExistsError as exc:
            raise ValueError(
                f"ALREADY_EXISTS: specification '{spec_id}' already exists; pass "
                "into_existing=True to the API or --into-existing to the CLI to import "
                "the package as its next draft"
            ) from exc
        try:
            for name in _PACKAGE_SECTIONS:
                shutil.copy(source_path / f"{name}.yaml", target / f"{name}.yaml")
            for relative in _PACKAGE_ASSET_DIRS:
                child = source_path / relative
                if child.is_dir():
                    shutil.copytree(child, target / relative)
            form = self._form_from_package(loaded, source_path, spec_id)
            metadata = {
                "id": spec_id,
                "title": study.title,
                "description": study.description,
                "version": 1,
                "status": "draft",
                "form": form,
                "provenance": {
                    "origin": "imported",
                    "imported_at": datetime.now(UTC).isoformat(),
                    "sessions": [],
                },
            }
            (target / "metadata.json").write_text(json.dumps(metadata, indent=2, sort_keys=True))
            persist_checklist(target, checklist_record(target))
            metadata["snapshot_digest"] = self._snapshot_package(target)
            self.persistence.record_package_version(
                spec_id, 1, self._package_content_hash(target), None, "draft", metadata
            )
        except BaseException:
            # The target did not exist when this call began; leave its id free.
            shutil.rmtree(target, ignore_errors=True)
            raise
        return metadata

    def _reimport_package(
        self,
        loaded: dict[str, Any],
        source_path: Path,
        specification_id: str,
        *,
        expected_version: int | None,
    ) -> dict[str, Any]:
        """Replace an existing specification's content with a package as its next draft.

        Runs inside ``_package_transaction``: the transaction restores the
        directory and the registry rows if any later step fails, and the caller
        has already validated the package before the first write.
        """
        current = self.get_specification(specification_id)
        if expected_version is not None and int(current["version"]) != expected_version:
            raise ValueError(
                f"EXPECTED_VERSION: expected {expected_version}, found {current['version']}"
            )
        directory = self._specification_dir(specification_id)
        # A package that is the specification's own directory must not be deleted
        # while it is read; its content already equals itself.
        if source_path.resolve() != directory.resolve():
            # The new version is the package exactly: a file the package no longer
            # has must not survive from an earlier version.
            for existing in directory.glob("*.yaml"):
                existing.unlink()
            for relative in _PACKAGE_ASSET_DIRS:
                shutil.rmtree(directory / relative, ignore_errors=True)
            # Only the members a first import copies, which the link check above
            # examined; a stray top-level YAML is dropped exactly as it is there.
            for name in _PACKAGE_SECTIONS:
                shutil.copy(source_path / f"{name}.yaml", directory / f"{name}.yaml")
            for relative in _PACKAGE_ASSET_DIRS:
                child = source_path / relative
                if child.is_dir():
                    shutil.copytree(child, directory / relative)
        study = loaded["study"]
        updated = {
            **current,
            "title": study.title,
            "description": study.description,
            "version": int(current["version"]) + 1,
            "status": "draft",
            "form": self._form_from_package(loaded, source_path, specification_id),
            # A re-import replaces the package's content exactly, so it replaces
            # the record: the new draft is imported and no session has changed it.
            "provenance": {
                "origin": "imported",
                "imported_at": datetime.now(UTC).isoformat(),
                "sessions": [],
            },
        }
        updated.pop("files", None)
        updated.pop("approved_version", None)
        updated.pop("approved_by", None)
        (directory / "metadata.json").write_text(
            json.dumps(self._metadata_for_storage(updated), indent=2, sort_keys=True)
        )
        # Later information may reopen earlier items: re-evaluate rules.
        persist_checklist(directory, checklist_record(directory))
        # The new draft descends from the latest approved version, as an edit does.
        parents = list(self.persistence.list_package_versions(specification_id))
        approved_parent = max(
            (int(item["version"]) for item in parents if item["status"] == "approved"),
            default=None,
        )
        updated["snapshot_digest"] = self._snapshot_package(directory)
        self.persistence.record_package_version(
            specification_id,
            int(updated["version"]),
            self._package_content_hash(directory),
            approved_parent,
            "draft",
            updated,
        )
        return updated

    @staticmethod
    def _form_from_package(
        loaded: dict[str, Any], source_path: Path, spec_id: str
    ) -> dict[str, Any]:
        """Reconstruct the editable form from the canonical package."""
        study = loaded["study"]
        openness = loaded["openness"]
        theory = loaded["theory"]
        domain = loaded["domain"]
        protocol = loaded["protocol"]
        outcomes = loaded["outcomes"]
        models = loaded["models"]

        def block_fields(value: Any, allowed: frozenset[str]) -> dict[str, Any]:
            dumped = value.model_dump(mode="json")
            return {key: dumped[key] for key in allowed if key in dumped}

        def raw_section(name: str) -> dict[str, Any] | None:
            path = source_path / f"{name}.yaml"
            if not path.is_file():
                return None
            try:
                value = yaml.safe_load(path.read_text())
            except yaml.YAMLError:
                return None
            return value if isinstance(value, dict) else None

        domain_fields = block_fields(domain, _DOMAIN_BLOCK_FIELDS)
        protocol_fields = block_fields(protocol, _PROTOCOL_BLOCK_FIELDS)
        # A canonical model fills defaults the package never declared: an empty
        # initialization becomes its default fields, a bare time model gains
        # null start/end/step. Rebuilding the form from the model alone made a
        # save invent those values in sections it did not touch, so keep the
        # package's own value where the file declares one.
        raw_domain = raw_section("domain")
        if raw_domain is not None:
            if "initialization" in raw_domain:
                domain_fields["initialization"] = raw_domain["initialization"]
            else:
                domain_fields.pop("initialization", None)
        raw_protocol = raw_section("protocol")
        if raw_protocol is not None:
            if "time_model" in raw_protocol:
                protocol_fields["time_model"] = raw_protocol["time_model"]
            else:
                protocol_fields.pop("time_model", None)

        prompts: dict[str, str] = {}
        prompt_dir = source_path / "prompts"
        if prompt_dir.is_dir():
            for path in sorted(prompt_dir.glob("*.txt")):
                prompts[path.stem] = path.read_text()
        form: dict[str, Any] = {
            "id": spec_id,
            "title": study.title,
            "description": study.description,
            "owners": study.owners,
            "source_citations": study.source_citations,
            "artifact_refs": study.artifact_refs,
            "processes": [p.model_dump(mode="json") for p in openness.processes],
            "theory": block_fields(theory, _THEORY_BLOCK_FIELDS),
            "domain": domain_fields,
            "protocol": protocol_fields,
            "outcomes": [o.model_dump(mode="json") for o in outcomes.outcomes],
            # Rebuilding the form without these dropped a package's datasets and
            # traces on import and at every guided approval.
            "datasets": [d.model_dump(mode="json") for d in outcomes.datasets],
            "traces": [t.model_dump(mode="json") for t in outcomes.traces],
            "models": [m.model_dump(mode="json") for m in models.models],
            "prompts": prompts,
            "schemas": GenesisService._read_schema_files(source_path),
            # The form carries one extensions block, written to every section;
            # leaving it out dropped whatever a package or an approved patch had
            # recorded there.
            "extensions": {
                name: body
                for section in (models, outcomes, protocol, domain, theory, openness, study)
                for name, body in section.extensions.items()
            },
        }
        return {
            key: value
            for key, value in form.items()
            if key in {"schemas", "prompts"} or value not in ({}, [])
        }

    @staticmethod
    def _read_schema_files(source_path: Path) -> dict[str, Any]:
        schemas: dict[str, Any] = {}
        for suffix in ("*.yaml", "*.yml", "*.json"):
            for path in sorted((source_path / "schemas").glob(suffix)):
                schemas[path.stem] = yaml.safe_load(path.read_text())
        return schemas

    def doctor(self) -> dict[str, Any]:
        """Operational diagnostics: versions, schema, WAL, durability, object integrity (AW-20)."""
        checks: dict[str, Any] = {}
        checks["durability"] = self.persistence.durability
        database = self.workspace / ".genesis/genesis.db"
        checks["database_present"] = database.is_file()
        checks["schema_current"] = (
            self.persistence.schema_version() == self.persistence.current_schema_version
        )
        checks["wal_mode"] = (
            self.persistence.connection.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
        )
        integrity_failures = 0
        inspected = 0
        for path in self.persistence.object_store.root.glob("??/*"):
            if not path.is_file():
                continue
            # A write in flight (.object-*) or an abandoned one (*.tmp) is not an
            # object; the store's own collector skips the same names. Hashed as
            # objects, a healthy store under load reported integrity failures.
            if path.name.startswith(".") or path.suffix == ".tmp":
                continue
            inspected += 1
            digest = path.parent.name + path.name
            try:
                if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
                    integrity_failures += 1
            except OSError:
                integrity_failures += 1
        # Since schema 12 a payload under the store's limit lives in
        # objects.content instead of a file (Issue #42). It is verified the same
        # way: its bytes must hash to the digest and match the recorded size.
        for digest, size, content in self.persistence.connection.execute(
            "SELECT digest, size, content FROM objects WHERE content IS NOT NULL"
        ):
            inspected += 1
            try:
                data = bytes(content)
                if len(data) != int(size) or hashlib.sha256(data).hexdigest() != digest:
                    integrity_failures += 1
            except (TypeError, ValueError):
                integrity_failures += 1
        checks["objects_inspected"] = inspected
        checks["object_integrity_failures"] = integrity_failures
        try:
            with self.persistence._lock:
                quick = self.persistence.connection.execute("PRAGMA quick_check").fetchall()
            checks["database_integrity"] = (
                "ok" if quick == [("ok",)] else "; ".join(str(row[0]) for row in quick[:5])
            )
        except sqlite3.DatabaseError as exc:
            checks["database_integrity"] = f"error: {exc}"
        stored_profiles = self._load_model_profiles()
        # A pasted api_key is stored in the profile file (owner-only), so the
        # workspace does hold a secret when any profile has one (M13).
        checks["credential_secrets_stored"] = any(
            bool(profile.get("api_key")) for profile in stored_profiles.values()
        )
        try:
            orphans = self.persistence.unreferenced_objects()
            checks["unreferenced_objects"] = len(orphans)
            checks["unreferenced_bytes"] = sum(size for _digest, size in orphans)
        except (OSError, sqlite3.DatabaseError):
            checks["unreferenced_objects"] = None
        try:
            usage = shutil.disk_usage(self.workspace)
            checks["disk_free_bytes"] = usage.free
            checks["disk_ok"] = usage.free > 100 * 1024 * 1024
        except OSError as exc:
            checks["disk_ok"] = False
            checks["disk_error"] = str(exc)
        checks["workspace_writable"] = os.access(self.workspace, os.W_OK)
        objects_dir = self.workspace / ".genesis" / "objects"
        checks["objects_readable"] = os.access(objects_dir, os.R_OK)
        credentials: dict[str, bool] = {
            str(profile_id): (
                True
                if profile.get("provider") == "answer-pool"
                else bool(
                    profile.get("api_key") or os.environ.get(str(profile.get("api_key_env", "")))
                )
            )
            for profile_id, profile in stored_profiles.items()
        }
        checks["credential_presence"] = credentials
        healthy = all(
            [
                checks["database_present"],
                checks["database_integrity"] == "ok",
                checks["schema_current"],
                checks["wal_mode"],
                integrity_failures == 0,
                checks.get("disk_ok", True),
                checks.get("workspace_writable", True),
                checks.get("objects_readable", True),
            ]
        )
        return {
            "status": "ok" if healthy else "degraded",
            "version": __version__,
            "workspace": str(self.workspace),
            "checks": checks,
        }

    def backup_database(self, destination: str | Path) -> dict[str, Any]:
        """Back up the entire local database and the object files it references (M5).

        A backup is of the whole workspace, never of one run, so there is no run
        id: the database and every object file its records reference travel
        together, as ``persistence.backup_to`` writes them.
        """
        target = self.resolve_path(destination)
        path = self.persistence.backup_to(target)
        return {
            "path": str(path),
            "objects_path": str(self.persistence.objects_backup_path(path)),
            "status": "backed-up",
        }

    def collect_garbage(
        self, *, apply: bool = False, grace_seconds: float = 3600.0
    ) -> dict[str, Any]:
        """Report -- and with ``apply`` remove -- object files nothing references (M6).

        Removal is refused while any run is marked running, since a commit in
        another process may be writing objects it has not recorded yet.
        """
        if apply:
            running = sorted(
                run["id"] for run in self.list_runs() if run.get("status") == "running"
            )
            if running:
                raise ValueError(
                    "GC_RUNS_ACTIVE: runs are marked running ("
                    + ", ".join(running[:5])
                    + "); collect garbage when no run is executing"
                )
        return self.persistence.collect_unreferenced_objects(
            apply=apply, grace_seconds=grace_seconds
        )

    def close(self) -> None:
        self._log_path = None
        self.persistence.close()

    def __enter__(self) -> GenesisService:
        return self

    def __exit__(self, *_args: Any) -> None:
        self.close()
