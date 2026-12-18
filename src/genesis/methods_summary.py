"""The ODD methods summary, read from a run's frozen record.

The summary follows the ODD protocol and adds the three code layers design note
T9 settles. ``odd_summary`` builds the whole summary (Issue #377): ODD's three
blocks -- ``overview``, ``design_concepts`` and ``details`` -- holding ODD's
seven elements, in ODD's order, each naming the sources it read and the sources
it could not read. Its **Submodels** element is the one ``submodels`` builds
(Issue #375): one entry for every process of the run's build, each marked with
exactly one of ``core executor``, ``declared package code`` or ``opaque code``,
annotated as outside code, supplied by the caller, an extension or unknown, and
carrying its declaration when it is declared package code.

Every value is read from the two things the caller passes: the run record
``GenesisService.get_run`` returns (its ``manifest`` and, for a replay child,
``replay_unsupplied_processes``) and the build directory the run was compiled
to. Nothing is read from the editable specification, and nothing imports,
resolves or runs a module a reference names: the declaration and the closure
YAML are data in the build, exactly as ``_process_code_labels`` reads it. The
model profiles are not read, so no endpoint, key-variable name or prompt text
reaches the result. An absent source is listed under ``unavailable``, its
fields take the missing-data value, and nothing raises.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import yaml  # type: ignore[import-untyped]

from genesis.execution_manifest import executor_code_reference
from genesis.service import _package_declaration_entry, _package_reference_parts

CORE_EXECUTOR = "core executor"
DECLARED_PACKAGE_CODE = "declared package code"
OPAQUE_CODE = "opaque code"

OUTSIDE_CODE = "outside code"
SUPPLIED_BY_THE_CALLER = "supplied by the caller"
EXTENSION = "extension"
UNKNOWN = "unknown"

UNREADABLE_DECLARATION = "declaration could not be read"
LABELS_NOT_RECORDED = "labels not recorded"

_ANNOTATION_ORDER = (OUTSIDE_CODE, SUPPLIED_BY_THE_CALLER, EXTENSION, UNKNOWN)
_MODEL_MODES = frozenset({"generative", "semantic-evaluator"})
_PROCESSES_SOURCE = "processes.json"
_DECLARATIONS_SOURCE = "closure/code/declarations.yaml"
_PROMPTS_SOURCE = "prompt_templates.json"

ODD_PROTOCOL = "ODD"

_PURPOSE_ELEMENT = "Purpose"
_ENTITIES_ELEMENT = "Entities, state variables, and scales"
_PROCESS_OVERVIEW_ELEMENT = "Process overview and scheduling"
_DESIGN_CONCEPTS_ELEMENT = "Design concepts"
_INITIALIZATION_ELEMENT = "Initialization"
_INPUT_DATA_ELEMENT = "Input data"

_STUDY_SOURCE = "closure/study.yaml"
_DOMAIN_SOURCE = "closure/domain.yaml"
_THEORY_SOURCE = "closure/theory.yaml"
_STATE_MODEL_SOURCE = "state_model.json"
_ARTIFACT_CATALOG_SOURCE = "artifact_catalog.json"
_PROTOCOL_SOURCE = "protocol.json"
_PROCESS_GRAPH_SOURCE = "process_graph.json"
_THEORY_PLAN_SOURCE = "theory_execution_plan.json"
_INITIALIZATION_SOURCE = "initialization.json"
_DATA_MANIFEST_SOURCE = "data_manifest.json"
_CODE_LABELS_SOURCE = "run.manifest.code_labels"
_CONVENTIONAL_STREAM = "conventional"
_STOCHASTIC_MODE = "stochastic"


def _read_json_source(
    build_path: Path | None, name: str, sources: set[str], unavailable: set[str]
) -> Any:
    """Read a build-relative JSON file, listing it as read or unavailable."""
    if build_path is None:
        unavailable.add(name)
        return None
    path = build_path / name
    if not path.is_file():
        unavailable.add(name)
        return None
    try:
        value = json.loads(path.read_text())
    except (OSError, ValueError):
        unavailable.add(name)
        return None
    sources.add(name)
    return value


def _manifest_mapping(
    manifest: Mapping[str, Any], key: str, sources: set[str], unavailable: set[str]
) -> Mapping[str, Any] | None:
    """A mapping the run manifest records under ``key``, listed as read or absent."""
    source = f"run.manifest.{key}"
    if key not in manifest:
        unavailable.add(source)
        return None
    sources.add(source)
    value = manifest.get(key)
    return value if isinstance(value, Mapping) else None


def _read_yaml_source(
    build_path: Path | None, name: str, sources: set[str], unavailable: set[str]
) -> Any:
    """Read a build-relative YAML file as data, listing it as read or unavailable."""
    if build_path is None:
        unavailable.add(name)
        return None
    path = build_path / name
    if not path.is_file():
        unavailable.add(name)
        return None
    try:
        value = yaml.safe_load(path.read_bytes())
    except (OSError, yaml.YAMLError, UnicodeDecodeError):
        unavailable.add(name)
        return None
    sources.add(name)
    return value


def _read_manifest_path(
    manifest: Mapping[str, Any],
    dotted: str,
    sources: set[str],
    unavailable: set[str],
) -> Any:
    """The value the run manifest records at ``dotted``, listed as read or absent.

    The source name is ``run.manifest.`` followed by the dotted path, so a
    reader can tell which run-manifest fact an element was built from. A key
    recorded as ``null`` is present and its value stays ``null``.
    """
    source = f"run.manifest.{dotted}"
    holder: Any = manifest
    for part in dotted.split("."):
        if not isinstance(holder, Mapping) or part not in holder:
            unavailable.add(source)
            return None
        holder = holder[part]
    sources.add(source)
    return holder


def _manifest_field(
    manifest: Mapping[str, Any],
    dotted: str,
    sources: set[str],
    unavailable: set[str],
    default: Any,
) -> Any:
    """A run-manifest field, ``default`` only when the key itself is absent.

    A key recorded as ``null`` is present and keeps ``null``, so only an absent
    key takes the default.
    """
    value = _read_manifest_path(manifest, dotted, sources, unavailable)
    if value is None and f"run.manifest.{dotted}" in unavailable:
        return default
    return value


def _record_field(document: Any, key: str, default: Any) -> Any:
    """A mapping's field, or ``default`` when the mapping or the field is absent."""
    if isinstance(document, Mapping):
        return document.get(key, default)
    return default


def _mapping_records(value: Any) -> list[Mapping[str, Any]]:
    """The mapping records of a list, in order; anything else reads as empty."""
    if not isinstance(value, list):
        return []
    return [record for record in value if isinstance(record, Mapping)]


def _element(name: str, sources: set[str], unavailable: set[str], **fields: Any) -> dict[str, Any]:
    """One ODD element: its name, its sorted source lists and its own fields."""
    return {
        "element": name,
        "sources": sorted(sources),
        "unavailable": sorted(unavailable),
        **fields,
    }


def _process_records(processes: Any) -> list[Mapping[str, Any]]:
    """The mapping records of a ``processes.json`` list, in file order."""
    if not isinstance(processes, list):
        return []
    return [process for process in processes if isinstance(process, Mapping)]


def _process_mode(process: Mapping[str, Any]) -> str:
    """The process's executor mode, with an omitted mode read as deterministic."""
    executor = process.get("executor")
    if not isinstance(executor, Mapping):
        return "deterministic"
    mode = executor.get("mode")
    return str(mode) if mode else "deterministic"


def _is_supplied(process: Mapping[str, Any]) -> bool:
    """Whether the build marks this deterministic process supplied at run time."""
    executor = process.get("executor")
    return (
        isinstance(executor, Mapping)
        and executor.get("mode") == "deterministic"
        and bool(executor.get("supplied_at_run_time"))
    )


def _outside_annotation(reference: str, identity: Mapping[str, Any] | None) -> dict[str, Any]:
    """The outside-code annotation of a ``module:attribute`` process.

    The reference and digest come from the run manifest's ``executor_code``
    record; without one, the reference is the process's own recorded reference
    and the digest is ``null``.
    """
    if isinstance(identity, Mapping):
        recorded_reference = identity.get("reference")
        if isinstance(recorded_reference, str) and recorded_reference:
            reference = recorded_reference
    source_sha256 = identity.get("source_sha256") if isinstance(identity, Mapping) else None
    return {
        "label": OUTSIDE_CODE,
        "reference": reference,
        "source_sha256": source_sha256 if isinstance(source_sha256, str) else None,
    }


def _caller_annotation(process_id: str, replay_unsupplied: set[str]) -> dict[str, Any]:
    """The supplied-by-the-caller annotation, with the replay's stated gap."""
    annotation: dict[str, Any] = {
        "label": SUPPLIED_BY_THE_CALLER,
        "replay_reproduces": False,
    }
    if process_id in replay_unsupplied:
        annotation["replay_unsupplied"] = True
    return annotation


def _extension_annotation(
    executor: Mapping[str, Any], extensions: Mapping[str, Any] | None
) -> dict[str, Any]:
    """The extension annotation, with the run manifest's version and hash."""
    extension_ref = executor.get("extension_ref")
    recorded = (
        extensions.get(extension_ref)
        if isinstance(extensions, Mapping) and isinstance(extension_ref, str)
        else None
    )
    version = recorded.get("version") if isinstance(recorded, Mapping) else None
    integrity_hash = recorded.get("integrity_hash") if isinstance(recorded, Mapping) else None
    return {
        "label": EXTENSION,
        "extension_ref": extension_ref,
        "version": version if isinstance(version, str) and version else UNKNOWN,
        "integrity_hash": (
            integrity_hash if isinstance(integrity_hash, str) and integrity_hash else UNKNOWN
        ),
    }


def _unknown_annotation(reason: str) -> dict[str, Any]:
    return {"label": UNKNOWN, "reason": reason}


def _code_record(reference: str, identity: Mapping[str, Any] | None) -> dict[str, Any]:
    """The code identity an entry carries, whatever its layer."""
    recorded_reference = identity.get("reference") if isinstance(identity, Mapping) else None
    source_sha256 = identity.get("source_sha256") if isinstance(identity, Mapping) else None
    return {
        "reference": (recorded_reference if isinstance(recorded_reference, str) else reference),
        "source_sha256": source_sha256 if isinstance(source_sha256, str) else None,
    }


def _declaration_record(build_path: Path | None, reference: str) -> dict[str, Any] | None:
    """The closure declaration binding a package reference, read as YAML data."""
    package = _package_reference_parts(reference)
    if package is None:
        return None
    _, entry = _package_declaration_entry(build_path, *package)
    return dict(entry) if entry is not None else None


def _layer_and_annotations(
    process: Mapping[str, Any],
    reference: str | None,
    label: Mapping[str, Any] | None,
    identity: Mapping[str, Any] | None,
    extensions: Mapping[str, Any] | None,
    replay_unsupplied: set[str],
) -> tuple[str, list[dict[str, Any]]]:
    """The one layer mark and the annotations of a process, from its record."""
    process_id = str(process.get("id"))
    mode = _process_mode(process)
    executor = process.get("executor")
    executor = executor if isinstance(executor, Mapping) else {}

    annotations: list[dict[str, Any]] = []
    if mode == "extension":
        annotations.append(_extension_annotation(executor, extensions))
        layer = OPAQUE_CODE
    elif _is_supplied(process):
        annotations.append(_caller_annotation(process_id, replay_unsupplied))
        layer = OPAQUE_CODE
    elif reference is None:
        layer = CORE_EXECUTOR
    elif not isinstance(label, Mapping):
        # A run frozen before ``code_labels`` existed: the reference's text
        # establishes the location, but not whether a declaration binds it.
        if _package_reference_parts(reference) is None:
            annotations.append(_outside_annotation(reference, identity))
        annotations.append(_unknown_annotation(LABELS_NOT_RECORDED))
        layer = OPAQUE_CODE
    elif label.get("supplied_by_caller"):
        annotations.append(_caller_annotation(process_id, replay_unsupplied))
        layer = OPAQUE_CODE
    elif label.get("outside_code"):
        annotations.append(_outside_annotation(reference, identity))
        layer = OPAQUE_CODE
    elif _package_reference_parts(reference) is not None:
        opaque = label.get("opaque")
        if opaque is False:
            layer = DECLARED_PACKAGE_CODE
        else:
            if opaque == "unknown":
                annotations.append(_unknown_annotation(UNREADABLE_DECLARATION))
            layer = OPAQUE_CODE
    else:
        layer = CORE_EXECUTOR

    annotations.sort(key=lambda annotation: _ANNOTATION_ORDER.index(annotation["label"]))
    return layer, annotations


def _model_fields(
    process: Mapping[str, Any],
    model_versions: Mapping[str, Any] | None,
    prompts: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """The model profile, model and prompt digest a model-backed entry names."""
    executor = process.get("executor")
    executor = executor if isinstance(executor, Mapping) else {}
    profile_id = executor.get("model_profile")
    recorded_model = (
        model_versions.get(profile_id)
        if isinstance(model_versions, Mapping) and isinstance(profile_id, str)
        else None
    )
    fields: dict[str, Any] = {
        "model_profile": profile_id,
        "model": (
            recorded_model if isinstance(recorded_model, str) and recorded_model else UNKNOWN
        ),
    }
    prompt_ref = process.get("prompt_ref")
    if isinstance(prompt_ref, str) and prompt_ref:
        template = prompts.get(prompt_ref) if isinstance(prompts, Mapping) else None
        fields["prompt"] = {
            "id": prompt_ref,
            "sha256": (
                hashlib.sha256(str(template).encode("utf-8")).hexdigest()
                if template is not None
                else None
            ),
        }
    return fields


def submodels(run: Mapping[str, Any], build_path: Path | None) -> dict[str, Any]:
    """The ODD Submodels element of a run, read from its frozen record.

    ``run`` is the record ``GenesisService.get_run`` returns and ``build_path``
    is the build directory the run names, or ``None``. The result has exactly
    ``element``, ``sources``, ``unavailable`` and ``processes``: one process
    entry for every record of the build's ``processes.json``, in that file's
    order. An absent build, file or record key is listed under ``unavailable``;
    nothing raises and nothing is written.
    """
    sources: set[str] = set()
    unavailable: set[str] = set()
    manifest_value = run.get("manifest") if isinstance(run, Mapping) else None
    manifest: Mapping[str, Any] = manifest_value if isinstance(manifest_value, Mapping) else {}
    replay_processes = run.get("replay_unsupplied_processes") if isinstance(run, Mapping) else None
    replay_unsupplied = {
        str(process_id)
        for process_id in (replay_processes if isinstance(replay_processes, list) else [])
    }

    processes = _process_records(
        _read_json_source(build_path, _PROCESSES_SOURCE, sources, unavailable)
    )
    references = {str(process.get("id")): executor_code_reference(process) for process in processes}
    has_code = any(reference for reference in references.values())
    has_models = any(_process_mode(process) in _MODEL_MODES for process in processes)
    has_model_prompts = has_models and any(
        isinstance(process.get("prompt_ref"), str) and process.get("prompt_ref")
        for process in processes
    )
    has_extensions = any(_process_mode(process) == "extension" for process in processes)
    has_package_code = any(
        reference and _package_reference_parts(reference) for reference in references.values()
    )

    code_labels = (
        _manifest_mapping(manifest, "code_labels", sources, unavailable) if has_code else None
    )
    executor_code = (
        _manifest_mapping(manifest, "executor_code", sources, unavailable) if has_code else None
    )
    model_versions = (
        _manifest_mapping(manifest, "model_versions", sources, unavailable) if has_models else None
    )
    extensions = (
        _manifest_mapping(manifest, "extensions", sources, unavailable) if has_extensions else None
    )
    prompts = (
        _read_json_source(build_path, _PROMPTS_SOURCE, sources, unavailable)
        if has_model_prompts
        else None
    )
    if has_package_code:
        declaration_path = build_path / _DECLARATIONS_SOURCE if build_path is not None else None
        if declaration_path is not None and declaration_path.is_file():
            sources.add(_DECLARATIONS_SOURCE)
        else:
            unavailable.add(_DECLARATIONS_SOURCE)

    entries: list[dict[str, Any]] = []
    for process in processes:
        process_id = str(process.get("id"))
        reference = references.get(process_id)
        label = code_labels.get(process_id) if isinstance(code_labels, Mapping) else None
        identity = executor_code.get(process_id) if isinstance(executor_code, Mapping) else None
        identity = identity if isinstance(identity, Mapping) else None
        layer, annotations = _layer_and_annotations(
            process, reference, label, identity, extensions, replay_unsupplied
        )
        entry: dict[str, Any] = {
            "process_id": process_id,
            "mode": _process_mode(process),
            "layer": layer,
            "annotations": annotations,
            "inputs": process.get("inputs"),
            "outputs": process.get("outputs"),
            "state_effects": process.get("state_effects"),
        }
        if _process_mode(process) in _MODEL_MODES:
            entry.update(_model_fields(process, model_versions, prompts))
        if reference:
            entry["code"] = _code_record(reference, identity)
        if layer == DECLARED_PACKAGE_CODE:
            declaration = _declaration_record(build_path, reference or "")
            if declaration is not None:
                entry["declaration"] = declaration
                declaration_sha256 = (
                    identity.get("declaration_sha256") if isinstance(identity, Mapping) else None
                )
                if isinstance(declaration_sha256, str):
                    entry["declaration_sha256"] = declaration_sha256
        entries.append(entry)

    return {
        "element": "Submodels",
        "sources": sorted(sources),
        "unavailable": sorted(unavailable),
        "processes": entries,
    }


def _purpose_element(build_path: Path | None) -> dict[str, Any]:
    """ODD's Purpose, from the study's own statement in the build's closure."""
    sources: set[str] = set()
    unavailable: set[str] = set()
    study = _read_yaml_source(build_path, _STUDY_SOURCE, sources, unavailable)
    return _element(
        _PURPOSE_ELEMENT,
        sources,
        unavailable,
        study_id=_record_field(study, "study_id", None),
        title=_record_field(study, "title", None),
        description=_record_field(study, "description", None),
        source_citations=_record_field(study, "source_citations", None),
    )


def _entities_element(build_path: Path | None, manifest: Mapping[str, Any]) -> dict[str, Any]:
    """ODD's entities: actors, state variables, artifacts and the scales."""
    sources: set[str] = set()
    unavailable: set[str] = set()
    domain = _read_yaml_source(build_path, _DOMAIN_SOURCE, sources, unavailable)
    state_model = _read_json_source(build_path, _STATE_MODEL_SOURCE, sources, unavailable)
    artifacts = _read_json_source(build_path, _ARTIFACT_CATALOG_SOURCE, sources, unavailable)
    protocol = _read_json_source(build_path, _PROTOCOL_SOURCE, sources, unavailable)
    max_events = _read_manifest_path(manifest, "realisation.max_events", sources, unavailable)
    return _element(
        _ENTITIES_ELEMENT,
        sources,
        unavailable,
        actors=[
            {
                "id": actor.get("id"),
                "theory_role": actor.get("theory_role"),
                "description": actor.get("description"),
            }
            for actor in _mapping_records(_record_field(domain, "actors", []))
        ],
        state_variables=[
            {
                "id": state.get("id"),
                "value_type": state.get("value_type"),
                "persistence": state.get("persistence"),
            }
            for state in _mapping_records(state_model)
        ],
        artifacts=[
            {
                "id": artifact.get("id"),
                "artifact_type": artifact.get("artifact_type"),
                "visibility": artifact.get("visibility"),
                "lifecycle_scope": artifact.get("lifecycle_scope"),
            }
            for artifact in _mapping_records(artifacts)
        ],
        scales={
            "time_model": _record_field(protocol, "time_model", None),
            "termination": _record_field(protocol, "termination", None),
            "max_events": max_events,
        },
    )


def _process_overview_element(build_path: Path | None) -> dict[str, Any]:
    """ODD's process overview: each process, its mode, trigger and dependencies."""
    sources: set[str] = set()
    unavailable: set[str] = set()
    processes = _process_records(
        _read_json_source(build_path, _PROCESSES_SOURCE, sources, unavailable)
    )
    graph = _read_json_source(build_path, _PROCESS_GRAPH_SOURCE, sources, unavailable)
    edges_by_process = graph if isinstance(graph, Mapping) else {}
    entries: list[dict[str, Any]] = []
    for process in processes:
        process_id = str(process.get("id"))
        entries.append(
            {
                "process_id": process_id,
                "mode": _process_mode(process),
                "trigger": process.get("trigger"),
                "theory_function": process.get("theory_function"),
                "dependencies": [
                    {
                        "dependency": edge.get("dependency"),
                        "delayed": edge.get("delayed"),
                        "delay": edge.get("delay"),
                    }
                    for edge in _mapping_records(edges_by_process.get(process_id))
                ],
            }
        )
    return _element(_PROCESS_OVERVIEW_ELEMENT, sources, unavailable, processes=entries)


def _random_process_entries(
    processes: list[Mapping[str, Any]], submodels_element: Mapping[str, Any]
) -> list[dict[str, Any]]:
    """The processes that draw random values, each with the stream it names.

    A process draws random values when its mode is ``stochastic`` or when its
    Submodels entry is declared package code whose declaration records
    ``draws_random: true``. The stream is the executor's ``random_stream``, or
    ``"conventional"`` when it names none, as the runtime chooses.
    """
    declared = {
        str(entry.get("process_id")): entry
        for entry in _mapping_records(submodels_element.get("processes"))
        if entry.get("layer") == DECLARED_PACKAGE_CODE
    }
    entries: list[dict[str, Any]] = []
    for process in processes:
        process_id = str(process.get("id"))
        declaration = declared.get(process_id)
        draws_random = _process_mode(process) == _STOCHASTIC_MODE or (
            isinstance(declaration, Mapping)
            and isinstance(declaration.get("declaration"), Mapping)
            and declaration["declaration"].get("draws_random") is True
        )
        if not draws_random:
            continue
        executor = process.get("executor")
        executor = executor if isinstance(executor, Mapping) else {}
        parameters = executor.get("parameters")
        parameters = parameters if isinstance(parameters, Mapping) else {}
        stream = parameters.get("random_stream")
        entries.append(
            {
                "process_id": process_id,
                "stream": (stream if isinstance(stream, str) and stream else _CONVENTIONAL_STREAM),
            }
        )
    return entries


def _design_concepts_element(
    build_path: Path | None,
    manifest: Mapping[str, Any],
    submodels_element: Mapping[str, Any],
) -> dict[str, Any]:
    """ODD's design concepts: theory, factors and conditions, stochasticity."""
    sources: set[str] = set()
    unavailable: set[str] = set()
    theory = _read_yaml_source(build_path, _THEORY_SOURCE, sources, unavailable)
    plan = _read_json_source(build_path, _THEORY_PLAN_SOURCE, sources, unavailable)
    protocol = _read_json_source(build_path, _PROTOCOL_SOURCE, sources, unavailable)
    processes = _process_records(
        _read_json_source(build_path, _PROCESSES_SOURCE, sources, unavailable)
    )
    # The declarations and code labels are read here only through the Submodels
    # entries, so this element names them exactly as Submodels does.
    for name in (_DECLARATIONS_SOURCE, _CODE_LABELS_SOURCE):
        if name in submodels_element.get("sources", []):
            sources.add(name)
        elif name in submodels_element.get("unavailable", []):
            unavailable.add(name)
    condition_factors = _manifest_field(
        manifest, "condition.factors", sources, unavailable, default={}
    )
    seeds = _manifest_field(manifest, "seeds", sources, unavailable, default={})
    return _element(
        _DESIGN_CONCEPTS_ELEMENT,
        sources,
        unavailable,
        theory={
            "theory_family": _record_field(theory, "theory_family", None),
            "constructs": _record_field(theory, "constructs", []),
            "theory_functions": [
                {
                    "process_id": str(process.get("id")),
                    "theory_function": process.get("theory_function"),
                }
                for process in processes
            ],
            "mechanism_bindings": _record_field(plan, "mechanism_bindings", []),
            "feedback_bindings": _record_field(plan, "feedback_bindings", []),
            "precedence_edges": _record_field(plan, "precedence_edges", []),
            "annotations": _record_field(plan, "annotations", []),
        },
        factors=_record_field(protocol, "factors", []),
        conditions=_record_field(protocol, "conditions", []),
        run_condition={
            "condition_id": _read_manifest_path(manifest, "condition_id", sources, unavailable),
            "condition_factors": condition_factors,
            "replication": _read_manifest_path(manifest, "replication", sources, unavailable),
        },
        stochasticity={
            "random_streams": _record_field(protocol, "random_streams", []),
            "matching": _record_field(protocol, "matching", {}),
            "seed_scheme": _read_manifest_path(manifest, "seed_scheme", sources, unavailable),
            "seeds": seeds,
            "processes": _random_process_entries(processes, submodels_element),
        },
    )


def _initialization_element(build_path: Path | None, manifest: Mapping[str, Any]) -> dict[str, Any]:
    """ODD's initialization: the recorded mode, initial states and run world."""
    sources: set[str] = set()
    unavailable: set[str] = set()
    recorded = _read_json_source(build_path, _INITIALIZATION_SOURCE, sources, unavailable)
    state_model = _read_json_source(build_path, _STATE_MODEL_SOURCE, sources, unavailable)
    run_initialization = _read_manifest_path(
        manifest, "realisation.initialization", sources, unavailable
    )
    return _element(
        _INITIALIZATION_ELEMENT,
        sources,
        unavailable,
        mode=_record_field(recorded, "mode", None),
        data_source=_record_field(recorded, "data_source", None),
        origin=_record_field(recorded, "origin", None),
        state_field=_record_field(recorded, "state_field", None),
        initial_states=[
            {"id": state.get("id"), "initial": state.get("initial")}
            for state in _mapping_records(state_model)
        ],
        run_initialization=run_initialization,
    )


def _input_data_element(build_path: Path | None) -> dict[str, Any]:
    """ODD's input data: the recorded asset paths and digests, not their contents."""
    sources: set[str] = set()
    unavailable: set[str] = set()
    manifest = _read_json_source(build_path, _DATA_MANIFEST_SOURCE, sources, unavailable)
    assets = dict(manifest) if isinstance(manifest, Mapping) else {}
    return _element(_INPUT_DATA_ELEMENT, sources, unavailable, assets=assets)


def odd_summary(run: Mapping[str, Any], build_path: Path | None) -> dict[str, Any]:
    """The whole ODD methods summary of a run, read from its frozen record.

    ``run`` is the record ``GenesisService.get_run`` returns and ``build_path``
    is the build directory the run names, or ``None``. The result has exactly
    ``protocol`` (``"ODD"``), ``overview``, ``design_concepts`` and ``details``;
    each block is ODD's elements in ODD's order, every element carrying its
    ``element`` name, the ``sources`` it read and the ``unavailable`` ones it
    could not. ``details``' Submodels element is exactly ``submodels(run,
    build_path)``. An absent build, file, key or record field is listed under
    that element's ``unavailable``, its fields take the missing-data value, and
    nothing raises, imports code or writes.
    """
    manifest_value = run.get("manifest") if isinstance(run, Mapping) else None
    manifest: Mapping[str, Any] = manifest_value if isinstance(manifest_value, Mapping) else {}
    submodels_element = submodels(run, build_path)
    return {
        "protocol": ODD_PROTOCOL,
        "overview": [
            _purpose_element(build_path),
            _entities_element(build_path, manifest),
            _process_overview_element(build_path),
        ],
        "design_concepts": [_design_concepts_element(build_path, manifest, submodels_element)],
        "details": [
            _initialization_element(build_path, manifest),
            _input_data_element(build_path),
            submodels_element,
        ],
    }
