"""Data-driven interactive elicitation engine (IEL-001..IEL-034).

Workflow packages under ``workflows/`` declare stages, questions, instructions,
owned paths, checklist ownership, completion rules, invalidation rules, and
templates. The registry validates packages; the session engine owns the
in-memory state machine; the assistant contracts are strict Pydantic models.
Canonical YAML and package versions remain owned by the existing
specification subsystem.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import re
import tempfile
import threading
import uuid
from collections import OrderedDict
from collections.abc import Callable, Iterable, Iterator, Mapping
from contextlib import contextmanager
from copy import deepcopy
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, cast

import yaml  # type: ignore[import-untyped]
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from genesis.errors import NotFoundError
from genesis.specification.models import StableId

WORKFLOW_COMPLETION_RULES = frozenset(
    {"required_checklist_complete", "no_consequential_ambiguity", "canonical_schema_valid"}
)
CANONICAL_SECTIONS = frozenset(
    {
        "study",
        "openness",
        "theory",
        "domain",
        "protocol",
        "outcomes",
        "models",
        "openness.processes",
        "theory.process_mappings",
        "domain.mechanisms",
        "domain.artifacts",
        "domain.states",
        "openness.inputs",
        "protocol.conditions",
        "protocol.factors",
        "outcomes.outcomes",
        "prompts",
        "schemas",
    }
)


def known_checklist_ids() -> set[str]:
    from genesis.checklists import CHECKLIST_ITEMS

    return {str(item["id"]) for item in CHECKLIST_ITEMS}


class CompletionRule(BaseModel):
    model_config = ConfigDict(extra="forbid")
    rule: str
    parameters: dict[str, Any] = Field(default_factory=dict)


class ClarificationPolicy(BaseModel):
    """Server-enforced question budget for one workflow stage."""

    model_config = ConfigDict(extra="forbid")
    max_turns: int = Field(default=5, ge=1, le=8)


class CriticalDecision(BaseModel):
    """One workflow-declared decision that can affect executable configuration."""

    model_config = ConfigDict(extra="forbid")
    id: StableId
    question: str
    rationale: str
    target_paths: tuple[str, ...]
    required: bool = True
    default_allowed: bool = False
    default_value: Any = None


class WorkflowStage(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: StableId
    title: str
    opening_question: str
    instructions: str
    owned_paths: tuple[str, ...]
    clarification: ClarificationPolicy = Field(default_factory=ClarificationPolicy)
    critical_decisions: tuple[CriticalDecision, ...] = ()
    checklist_items: tuple[StableId, ...] = ()
    ambiguity_topics: tuple[StableId, ...] = ()
    completion_rules: tuple[CompletionRule, ...] = ()
    templates: dict[str, str] = Field(default_factory=dict)
    # Template bodies, resolved once at registry load. The assistant has to see
    # the shape it is drafting into while it is still deciding what to ask; a
    # bare file path told it nothing and it invented its own vocabulary.
    template_texts: dict[str, str] = Field(default_factory=dict)
    depends_on: tuple[StableId, ...] = ()
    approval_required: bool = True
    # A stage-specific instruction for the intent check, appended to the request
    # as its own section when non-empty. Empty by default so the requests of
    # every stage that does not set it stay byte-identical to what they were.
    intent_check: str = ""


class TheoryTemplate(BaseModel):
    """A file-defined set of theoretical functions and elicitation questions."""

    model_config = ConfigDict(extra="forbid")
    id: StableId
    functions: tuple[StableId, ...]
    questions: tuple[str, ...] = ()


#: The response contracts a kept version must carry, beside the top-level package's.
RESPONSE_SCHEMA_NAMES = (
    "assistant-evaluation.schema.json",
    "specification-patch.schema.json",
)


class WorkflowDefinition(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: StableId
    version: str
    title: str
    instructions: str = ""
    instructions_path: str | None = None
    session_persistence: Literal["memory", "disk"] = "disk"
    stages: tuple[WorkflowStage, ...]
    invalidation: dict[str, tuple[str, ...]] = Field(default_factory=dict)
    theory_templates: dict[str, TheoryTemplate] = Field(default_factory=dict)
    # The response contracts loaded from this definition's own package directory.
    # They travel with the definition so a session runs against the schemas of
    # the version it recorded, never against the package the root points at now.
    response_schemas: dict[str, dict[str, Any]] = Field(default_factory=dict)

    def response_schema(self, name: str) -> dict[str, Any]:
        return self.response_schemas.get(name, {})

    def stage(self, stage_id: str) -> WorkflowStage:
        for stage in self.stages:
            if stage.id == stage_id:
                return stage
        raise NotFoundError(stage_id)

    def next_stage(self, stage_id: str) -> WorkflowStage | None:
        for index, stage in enumerate(self.stages):
            if stage.id == stage_id and index + 1 < len(self.stages):
                return self.stages[index + 1]
        return None

    def instructions_text(self) -> str:
        if self.instructions:
            return self.instructions
        return ""

    def dependants_of(self, stage_id: str) -> tuple[str, ...]:
        """Return transitive dependants in declared workflow order."""
        self.stage(stage_id)
        dependent_ids = {stage_id}
        result: list[str] = []
        for stage in self.stages:
            if stage.id == stage_id:
                continue
            if any(dependency in dependent_ids for dependency in stage.depends_on):
                dependent_ids.add(stage.id)
                result.append(stage.id)
        return tuple(result)


def sanitised_candidate(
    current: dict[str, Any], candidate: dict[str, Any]
) -> dict[str, dict[str, Any]]:
    """Keep each patched section's fields its canonical model declares.

    The filter once kept only keys the *current* document already had, so a
    patch adding a legitimate field was silently undone -- a fresh study has no
    ``extensions``, and the default workflow's two required foundation decisions
    are written under ``/study/extensions``: approved as covered, stored nowhere.
    """
    from genesis.compiler import CANONICAL

    result = dict(candidate)
    for section, original in current.items():
        if section in {"schemas", "prompts"} or not isinstance(original, dict):
            continue
        if not isinstance(candidate.get(section), dict):
            continue
        model = CANONICAL.get(section)
        known = set(original) | {"schema_version", "study_id"}
        if model is not None:
            known |= set(model.model_fields)
        sanitised = {key: value for key, value in candidate[section].items() if key in known}
        if "schema_version" in original and "schema_version" not in sanitised:
            sanitised["schema_version"] = original["schema_version"]
        if "study_id" in original:
            # Identity is derived from the specification, never the patch.
            sanitised["study_id"] = original["study_id"]
        result[section] = sanitised
    return result


def apply_operations(
    current: dict[str, Any], operations: tuple[Any, ...] | list[Any]
) -> dict[str, Any]:
    """Apply add/replace/remove operations over dict/list projections (IEL-021).

    Paths are slash segments; ``-`` appends to a list; integer segments index a
    list. On a list, ``add`` at an existing index inserts before it (JSON-Patch)
    and ``replace`` overwrites; an index at the end appends. Mapping keys are
    created or overwritten by either; removal requires the target to exist.
    """
    import copy as _copy

    result: dict[str, Any] = _copy.deepcopy(current)
    for operation in operations:
        op = str(operation.op)
        raw_path = str(operation.path)
        if not raw_path.startswith("/"):
            raise ValueError(f"PATCH_PATH_FORBIDDEN: path '{raw_path}' must start with '/'")
        segments = [segment for segment in raw_path.split("/") if segment]
        if not segments:
            raise ValueError(f"PATCH_PATH_FORBIDDEN: empty path '{raw_path}'")
        node: Any = result
        for index, segment in enumerate(segments):
            is_last = index == len(segments) - 1
            if isinstance(node, list):
                if segment == "-":
                    if not is_last:
                        raise ValueError(
                            f"PATCH_PATH_FORBIDDEN: '-' must be the last segment in '{raw_path}'"
                        )
                    if op == "remove":
                        if not node:
                            raise ValueError(f"PATCH_PATH_FORBIDDEN: list is empty at '{raw_path}'")
                        node.pop()
                    else:
                        node.append(operation.value)
                    break
                if not segment.isdigit():
                    raise ValueError(f"PATCH_PATH_FORBIDDEN: invalid list index '{segment}'")
                position = int(segment)
                if position >= len(node):
                    if op == "remove":
                        raise ValueError(f"PATCH_PATH_FORBIDDEN: no element at '{raw_path}'")
                    if not is_last:
                        raise ValueError(f"PATCH_PATH_FORBIDDEN: unknown target '{raw_path}'")
                    node.append(operation.value)
                    break
                if is_last:
                    if op == "remove":
                        del node[position]
                    elif op == "add":
                        node.insert(position, operation.value)
                    else:
                        node[position] = operation.value
                    break
                node = node[position]
            else:
                if not isinstance(node, dict):
                    raise ValueError(f"PATCH_PATH_FORBIDDEN: cannot descend into '{raw_path}'")
                if is_last:
                    if op == "remove":
                        if segment not in node:
                            raise ValueError(f"PATCH_PATH_FORBIDDEN: no key '{segment}'")
                        del node[segment]
                    else:
                        node[segment] = operation.value
                    break
                if segment not in node or not isinstance(node[segment], (dict, list)):
                    if segment not in node and op == "add":
                        node[segment] = {}
                    else:
                        raise ValueError(f"PATCH_PATH_FORBIDDEN: unknown target '{raw_path}'")
                node = node[segment]
    return result


def _path_segments(path: str) -> list[str]:
    return [segment for segment in path.split("/") if segment]


def _value_at_path(document: Any, path: str) -> tuple[bool, Any]:
    """The value at a slash path, and whether the path is present at all."""
    node = document
    for segment in _path_segments(path):
        if isinstance(node, Mapping):
            if segment not in node:
                return False, None
            node = node[segment]
            continue
        if isinstance(node, list):
            if not segment.isdigit() or int(segment) >= len(node):
                return False, None
            node = node[int(segment)]
            continue
        return False, None
    return True, node


def _canonical_value_at(document: Mapping[str, Any], path: str) -> tuple[bool, Any]:
    """The value at a path after its canonical section model fills its defaults.

    A patch that writes a factor without the model's ``branchable`` default is
    changing nothing, so comparing the raw operation value with the accepted
    one would refuse a value the researcher did not actually change.
    """
    from genesis.compiler import CANONICAL

    segments = _path_segments(path)
    if not segments:
        return _value_at_path(document, path)
    section = segments[0]
    model = CANONICAL.get(section)
    section_present, section_value = _value_at_path(document, f"/{section}")
    if model is None or not section_present or not isinstance(section_value, Mapping):
        return _value_at_path(document, path)
    try:
        normalized = model.model_validate(section_value).model_dump(mode="json")
    except ValidationError:
        return _value_at_path(document, path)
    if len(segments) == 1:
        return True, normalized
    return _value_at_path(normalized, "/" + "/".join(segments[1:]))


def _normalized_owned_path(path: str) -> str:
    return path.rstrip("/") or "/"


def _paths_owned_within(
    workflow: WorkflowDefinition, stage: WorkflowStage
) -> dict[str, tuple[str, str]]:
    """Paths another stage owns under one this stage owns, with the broader path.

    The value is the broader path and its owning stage.  ``/protocol/factors``
    under ``/protocol`` is the case a workflow may declare: the more specific
    owner takes the value, and the broader owner must leave it alone.
    """
    protected: dict[str, tuple[str, str]] = {}
    for candidate in workflow.stages:
        if candidate.id == stage.id:
            continue
        for owned in candidate.owned_paths:
            normalized = _normalized_owned_path(owned)
            for broader in stage.owned_paths:
                # This is the one nesting relation: the broader path's
                # normalisation deliberately keeps the root's empty prefix, so
                # ``/`` protects every path beneath it.
                if normalized != broader.rstrip("/") and normalized.startswith(
                    broader.rstrip("/") + "/"
                ):
                    protected.setdefault(normalized, (broader, candidate.id))
                    break
    return protected


def paths_owned_within(workflow: WorkflowDefinition, stage: WorkflowStage) -> dict[str, str]:
    """Paths another stage owns strictly beneath one this stage owns."""
    return {path: owner for path, (_broader, owner) in _paths_owned_within(workflow, stage).items()}


def _protected_sub_paths(workflow: WorkflowDefinition) -> dict[str, tuple[str, str]]:
    """Each owned path that lies strictly beneath a path another stage owns.

    The nesting relation is the one ``paths_owned_within`` reads: a path owned by
    one stage and lying under a path another stage owns is protected.  The value
    is that broader path and the stage that owns it.
    """
    protected: dict[str, tuple[str, str]] = {}
    for broader_owner in workflow.stages:
        for sub_path, (broader, _sub_owner) in _paths_owned_within(workflow, broader_owner).items():
            protected.setdefault(sub_path, (broader, broader_owner.id))
    return protected


def _protected_path_refusal(path: str, owner: str) -> ValueError:
    return ValueError(
        f"PATCH_PATH_FORBIDDEN: operation path '{path}' is protected: the "
        f"'{owner}' stage owns it, and only that stage may change it"
    )


def validate_protected_paths(
    workflow: WorkflowDefinition,
    stage: WorkflowStage,
    current: Mapping[str, Any],
    candidate: Mapping[str, Any],
) -> None:
    """Refuse a patch that changes a path another stage owns more specifically.

    The comparison is on the applied result, so a whole-section ``replace`` is
    covered as well as an operation on the protected path itself. Both sides are
    the canonical form: a section that leaves out a field its model defaults
    still holds that default, so omitting an empty ``factors`` list changes
    nothing, while a genuinely missing value counts as a value the broader stage
    may neither create nor remove. A write that keeps the value is accepted.
    """
    for path, owner in paths_owned_within(workflow, stage).items():
        current_present, current_value = _canonical_value_at(current, path)
        candidate_present, candidate_value = _canonical_value_at(candidate, path)
        if current_present != candidate_present:
            raise _protected_path_refusal(path, owner)
        if current_present and current_value != candidate_value:
            raise _protected_path_refusal(path, owner)


_CODE_PREFIX = "/code"
_CODE_DECLARATIONS = "declarations.yaml"


def is_code_path(path: str) -> bool:
    """Whether an operation names the package's ``code/`` directory."""
    return path == _CODE_PREFIX or path.startswith(_CODE_PREFIX + "/")


def code_file_name(path: str) -> str | None:
    """The file under ``code/`` an operation may name, or None when it may not.

    Only ``code/<module>.py`` with ``<module>`` a Python identifier and
    ``code/declarations.yaml`` are code paths; everything else under ``code/``
    is refused.
    """
    if not path.startswith(_CODE_PREFIX + "/"):
        return None
    name = path[len(_CODE_PREFIX) + 1 :]
    if name == _CODE_DECLARATIONS:
        return name
    if not name.endswith(".py"):
        return None
    module = name[: -len(".py")]
    return name if module.isidentifier() else None


def _stage_owns_openness(stage: WorkflowStage) -> bool:
    """Whether the stage owns ``/openness``, directly or through a broader path."""
    for owned in stage.owned_paths:
        normalized = _normalized_owned_path(owned)
        if normalized == "/openness":
            return True
        if normalized == "/" or "/openness".startswith(normalized + "/"):
            return True
    return False


def _stage_owns_prompts(stage: WorkflowStage) -> bool:
    """Whether the stage owns ``/prompts``, directly or through a broader path."""
    for owned in stage.owned_paths:
        normalized = _normalized_owned_path(owned)
        if normalized == "/prompts":
            return True
        if normalized == "/" or "/prompts".startswith(normalized + "/"):
            return True
    return False


_MISSING_PROMPT_MESSAGE = re.compile(r"^prompt '([^']+)' is not present in prompts/")


def _explained_prompt_refusal(message: str) -> str:
    """Keep the compiler's missing-prompt refusal and say what to do about it."""
    match = _MISSING_PROMPT_MESSAGE.match(message)
    if match is None:
        return message
    prompt_id = match.group(1)
    return (
        f"{message} A proposal starts from the stored specification, not from the "
        f"pending guided draft, so propose the prompt at /prompts/{prompt_id}."
    )


def _explain_missing_prompt_refusals(validation: dict[str, Any]) -> None:
    """Extend each missing-prompt REF_PROMPT entry in an agent preview."""
    for name in ("errors", "warnings", "compile_errors", "compile_warnings"):
        entries = validation.get(name)
        if not isinstance(entries, list):
            continue
        for entry in entries:
            if isinstance(entry, dict) and entry.get("code") == "REF_PROMPT":
                entry["message"] = _explained_prompt_refusal(str(entry.get("message") or ""))


def code_digest(code_dir: Path) -> str:
    """The sha256 over ``code/``: each sorted POSIX path, NUL, then its bytes."""
    digest = hashlib.sha256()
    if code_dir.is_dir():
        files = sorted(
            (path.relative_to(code_dir).as_posix(), path)
            for path in code_dir.rglob("*")
            if path.is_file()
        )
        for relative, path in files:
            digest.update(relative.encode("utf-8"))
            digest.update(b"\0")
            digest.update(path.read_bytes())
    return digest.hexdigest()


def _declaration_items(code_dir: Path) -> list[dict[str, Any]]:
    """Each declarations entry beside its module's text, malformed entries included."""
    try:
        document = yaml.safe_load((code_dir / _CODE_DECLARATIONS).read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError):
        return []
    if not isinstance(document, Mapping):
        return []
    entries = document.get("functions")
    if not isinstance(entries, list):
        return []
    items: list[dict[str, Any]] = []
    for entry in entries:
        module = entry.get("module") if isinstance(entry, Mapping) else None
        if not isinstance(module, str):
            module = None
        module_text: str | None = None
        if module is not None and module.isidentifier():
            try:
                module_text = (code_dir / f"{module}.py").read_text(encoding="utf-8")
            except OSError:
                module_text = None
        items.append({"entry": entry, "module": module, "module_text": module_text})
    return items


class PatchPreviewService:
    """Deterministic patch preview: applies, canonicalizes, inspects, diffs (IEL-024)."""

    def __init__(self, service: Any) -> None:
        self.service = service

    def preview(
        self,
        *,
        patch: Any,
        stage: WorkflowStage,
        workflow: WorkflowDefinition,
        current_form: dict[str, Any],
        source_turn_ids: set[int],
        package_hash: str,
        package_provenance: Mapping[str, Any] | None = None,
        live_directory: Path | None = None,
        code_operations: bool = False,
    ) -> dict[str, Any]:
        import difflib
        import tempfile as _tempfile

        patch.validate_turn_references(source_turn_ids)
        if code_operations:
            code_patch = tuple(
                operation for operation in patch.operations if is_code_path(str(operation.path))
            )
            canonical_patch = tuple(
                operation for operation in patch.operations if not is_code_path(str(operation.path))
            )
            patch.model_copy(update={"operations": canonical_patch}).validate_owned_paths(
                stage.owned_paths
            )
            self.validate_code_operations(code_patch, stage=stage, live_directory=live_directory)
        else:
            code_patch = ()
            canonical_patch = patch.operations
            patch.validate_owned_paths(stage.owned_paths)
        current_canonical = self.service._canonical_specification(current_form)
        current_canonical["schemas"] = current_form.get("schemas", {})
        # Seeded so a patch that touches one prompt keeps the others.
        current_canonical["prompts"] = current_form.get("prompts", {})
        candidate: dict[str, Any] = apply_operations(current_canonical, canonical_patch)
        validate_protected_paths(workflow, stage, current_canonical, candidate)
        self.service._validate_schema_files(candidate.get("schemas", {}))
        candidate = sanitised_candidate(current_canonical, candidate)
        # A section the patch removed is written empty: the live overlay below
        # would otherwise keep the old file while the diff shows it gone.
        for name in current_canonical:
            candidate.setdefault(name, {})
        yaml_files = {
            f"{name}.yaml": yaml.safe_dump(value, sort_keys=False)
            for name, value in candidate.items()
        }
        with _tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            # Overlay the candidate on the live package so cross-layer checks and
            # checklist rules evaluate the FULL candidate-aware package.
            if live_directory is not None and live_directory.is_dir():
                import shutil as _shutil

                for path in live_directory.rglob("*"):
                    if not path.is_file() or path.name in {"metadata.json", "checklist.json"}:
                        continue
                    relative = path.relative_to(live_directory)
                    target = tmp_path / relative
                    target.parent.mkdir(parents=True, exist_ok=True)
                    _shutil.copy2(path, target)
            live_code_digest: str | None = None
            code_diffs: dict[str, str] = {}
            declarations: list[dict[str, Any]] = []
            if code_operations:
                live_code = tmp_path / "code"
                # The digest is the live package's, taken over the same bytes
                # the copy above put in the temporary directory, before the
                # code overlay changes them.
                live_code_digest = code_digest(live_code)
                code_files = [
                    (operation, name)
                    for operation in code_patch
                    if (name := code_file_name(str(operation.path))) is not None
                ]
                changed = sorted({name for _operation, name in code_files})
                before_text = {
                    name: (live_code / name).read_text(encoding="utf-8")
                    if (live_code / name).is_file()
                    else ""
                    for name in changed
                }
                for operation, name in code_files:
                    target = live_code / name
                    if str(operation.op) == "remove":
                        target.unlink(missing_ok=True)
                    else:
                        live_code.mkdir(parents=True, exist_ok=True)
                        target.write_text(str(operation.value), encoding="utf-8")
                declarations = _declaration_items(live_code)
                for name in changed:
                    target = live_code / name
                    after_text = target.read_text(encoding="utf-8") if target.is_file() else ""
                    difference = list(
                        difflib.unified_diff(
                            before_text[name].splitlines(),
                            after_text.splitlines(),
                            fromfile=f"code/{name} (current)",
                            tofile=f"code/{name} (candidate)",
                            lineterm="",
                        )
                    )
                    if difference:
                        code_diffs[f"code/{name}"] = "\n".join(difference)
            for name, text in yaml_files.items():
                (tmp_path / name).write_text(text)
            schema_dir = tmp_path / "schemas"
            schema_dir.mkdir(exist_ok=True)
            for existing in schema_dir.iterdir():
                if existing.is_file() and existing.suffix in {".json", ".yaml", ".yml"}:
                    if (
                        existing.stem not in candidate.get("schemas", {})
                        or existing.suffix != ".json"
                    ):
                        existing.unlink()
            for schema_id, content in candidate.get("schemas", {}).items():
                (schema_dir / f"{schema_id}.json").write_text(json.dumps(content))
            prompts = candidate.get("prompts")
            prompt_dir = tmp_path / "prompts"
            if isinstance(prompts, dict) and prompt_dir.exists():
                for existing in prompt_dir.glob("*.txt"):
                    if existing.stem not in prompts:
                        existing.unlink()
            prompt_errors = (
                write_candidate_prompts(prompt_dir, prompts)
                if isinstance(prompts, dict) and prompts
                else []
            )
            validation = self._inspect(
                tmp_path,
                stage=stage,
                workflow=workflow,
                agent_session=code_operations,
                package_provenance=package_provenance,
            )
            if prompt_errors:
                validation = dict(validation)
                validation["errors"] = [*(validation.get("errors") or []), *prompt_errors]
            from genesis.compiler import StudyCompiler as _Compiler
            from genesis.compiler import ValidationIssue

            # Run the FULL compiler validation (cross-layer checks such as
            # THEORY_FUNCTION_MISSING) over the candidate so errors surface in
            # the preview instead of only at approval.
            try:
                _Compiler(
                    tmp_path,
                    theory_templates=self.service._workflow_registry.theory_templates(),
                    package_provenance=package_provenance,
                ).compile(tmp_path / "build")
                validation = dict(validation)
                validation["compile_errors"] = []
            except ValidationIssue as exc:
                validation = dict(validation)
                raw_errors = [
                    {
                        "code": getattr(issue, "code", "COMPILE"),
                        "path": getattr(issue, "json_pointer", ""),
                        "source_file": getattr(issue, "source_file", ""),
                        "message": getattr(issue, "message", str(issue)),
                        **({"dependency_section": dependency} if dependency else {}),
                    }
                    for issue, dependency in zip(exc.issues, exc.dependency_sections, strict=True)
                ]
                validation["compile_errors"] = _mark_compile_errors(raw_errors, workflow, stage)
            # A defect introduced in one layer otherwise stays silent until the
            # final stage gates on compilation -- three approvals later, where
            # fixing it means reopening and invalidating everything downstream.
            # Errors that belong to a layer already elicited are shown now,
            # except those the mark defers to a later stage.
            compile_errors = validation.get("compile_errors") or []
            settled = _settled_compile_errors(
                [
                    {key: error.get(key) for key in ("code", "path", "source_file", "message")}
                    for error in compile_errors
                ],
                workflow,
                stage,
            )
            deferred = {
                (
                    error.get("code"),
                    error.get("path"),
                    error.get("source_file"),
                    error.get("message"),
                )
                for error in compile_errors
                if error.get("blocking") is False
            }
            validation["compile_warnings"] = [
                warning
                for warning in settled
                if (
                    warning.get("code"),
                    warning.get("path"),
                    warning.get("source_file"),
                    warning.get("message"),
                )
                not in deferred
            ]
            if code_operations and _stage_owns_prompts(stage):
                _explain_missing_prompt_refusals(validation)
            loaded = _Compiler(
                tmp_path,
                theory_templates=self.service._workflow_registry.theory_templates(),
                stored=True,
            )._load()
            # The workspace's profile store decides this, so it cannot be part
            # of the compiler's own report; the preview adds it beside the
            # package warnings without touching what is inspected or built.
            validation["warnings"] = [
                *validation.get("warnings", []),
                *self.service._model_profile_warnings(
                    (model.model_dump(mode="json") for model in loaded["models"].models),
                    (process.model_dump(mode="json") for process in loaded["openness"].processes),
                ),
            ]
            candidate_form = self.service._form_from_package(
                loaded, tmp_path, current_form.get("id", "")
            )
            # The form holds one extensions block, the union over sections, so a
            # name the patch removed from a section would come straight back.
            removed = {
                name
                for section, original in current_canonical.items()
                if isinstance(original, dict)
                for name in original.get("extensions") or {}
                if name not in ((candidate.get(section) or {}).get("extensions") or {})
            }
            if removed:
                kept = {
                    name: body
                    for name, body in (candidate_form.get("extensions") or {}).items()
                    if name not in removed
                }
                candidate_form = {k: v for k, v in candidate_form.items() if k != "extensions"}
                if kept:
                    candidate_form["extensions"] = kept
        diffs = {}
        for name in sorted(set(current_canonical) | set(candidate)):
            before = yaml.safe_dump(current_canonical.get(name, {}), sort_keys=False).splitlines()
            after = yaml.safe_dump(candidate.get(name, {}), sort_keys=False).splitlines()
            difference = list(
                difflib.unified_diff(
                    before,
                    after,
                    fromfile=f"{name}.yaml (current)",
                    tofile=f"{name}.yaml (candidate)",
                    lineterm="",
                )
            )
            if difference:
                diffs[f"{name}.yaml"] = "\n".join(difference)
        result = {
            "candidate_form": candidate_form,
            "yaml_files": yaml_files,
            "diffs": {**code_diffs, **diffs},
            "validation": validation,
            "base_package_version": patch.base_specification_version,
            "package_hash": package_hash,
            "evidence": [item.model_dump(mode="json") for item in patch.evidence],
            "assumptions": [item.model_dump(mode="json") for item in patch.assumptions],
            "unresolved_questions": list(patch.unresolved_questions),
            "checklist_changes": [{"item_id": item} for item in patch.affected_checklist_items],
        }
        if code_operations:
            result["code_digest"] = live_code_digest
            result["declarations"] = declarations
        return result

    @staticmethod
    def validate_code_operations(
        operations: Iterable[Any],
        *,
        stage: WorkflowStage,
        live_directory: Path | None,
    ) -> None:
        """Refuse code paths and values the preview may not overlay."""
        operations = tuple(operations)
        if not operations:
            return
        if not _stage_owns_openness(stage):
            raise ValueError(
                "PATCH_PATH_FORBIDDEN: a code operation needs a stage that owns /openness"
            )
        live_code = (live_directory / "code") if live_directory is not None else None
        for operation in operations:
            path = str(operation.path)
            name = code_file_name(path)
            if name is None:
                raise ValueError(
                    f"PATCH_PATH_FORBIDDEN: operation path '{path}' is not package code"
                )
            if str(operation.op) in {"add", "replace"}:
                if not isinstance(operation.value, str) or not operation.value:
                    raise ValueError(
                        f"ASSISTANT_OUTPUT_INVALID: code operation '{path}' needs the file's "
                        "whole text as a non-empty string"
                    )
            elif live_code is None or not (live_code / name).is_file():
                raise ValueError(
                    f"PATCH_PATH_FORBIDDEN: operation path '{path}' removes a file the live "
                    "code/ lacks"
                )

    def _inspect(
        self,
        package_dir: Path,
        *,
        stage: WorkflowStage,
        workflow: WorkflowDefinition,
        agent_session: bool = False,
        package_provenance: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        from genesis.assistant import StudyAssistant
        from genesis.checklists import evaluate_rules

        report = (
            StudyAssistant(theory_templates=self.service._workflow_registry.theory_templates())
            .inspect_package(package_dir)
            .as_dict()
        )
        issues = report.get("issues", []) if isinstance(report, dict) else []
        errors, warnings = stage_scoped_issues(issues, workflow=workflow, stage=stage)
        # The guided path cannot bind study code, so its openness preview lists
        # every process whose executor needs it beside the package's own issues.
        errors = [
            *errors,
            *guided_needs_study_code_issues(
                package_dir,
                workflow=workflow,
                stage=stage,
                agent_session=agent_session,
            ),
            *stage_declaration_issues(
                package_dir,
                stage=stage,
                package_provenance=package_provenance,
            ),
        ]
        checklist = {}
        try:
            checklist = evaluate_rules(package_dir)
        except Exception:
            checklist = {}
        return {
            "errors": [_preview_issue(item) for item in errors],
            "warnings": [_preview_issue(item) for item in warnings],
            "checklist": {key: value for key, value in checklist.items() if isinstance(value, str)},
            "summary": report.get("summary", "") if isinstance(report, dict) else "",
        }


GUIDED_NEEDS_STUDY_CODE = "GUIDED_NEEDS_STUDY_CODE"

_GUIDED_NEEDS_STUDY_CODE_PHRASE = "the guided path cannot build it without study code"

# The remedy an agent session gets: it is already on the agent path, and a
# declared package code binding is what makes the process buildable there.
_AGENT_NEEDS_STUDY_CODE_REMEDY = (
    "In an agent session, a computational or stochastic process is built from a "
    "package:<module>:<function> reference that an entry of code/declarations.yaml "
    "binds; propose the code and its declaration at this stage. Each bound declaration "
    "states its assumption, its rationale and its evidence_refs citing the recorded "
    "turns that asked for it; the openness preview refuses one without them with "
    "DECLARATION_UNSTATED."
)

# Appended after the remedy sentence when a refused process reads a stated
# factor whose every reader the guided path refuses. The factor names go in
# ``{noun}`` and ``{names}``; the rest is one fixed phrase for every refusal.
_GUIDED_FACTOR_DEPENDENCE_PHRASE = (
    "The design cannot be run on the guided path without the stated {noun} {names}."
)


def _guided_reads_factor(path: str, factor: str) -> bool:
    """Whether ``path`` reads ``factor``, by the terms ``FACTOR_UNREAD`` uses."""
    if path in {"condition", "condition.factors"}:
        return True
    named = f"condition.factors.{factor}"
    return path == named or path.startswith(f"{named}.")


def _guided_path_factors(paths: Iterable[str], factors: Iterable[str]) -> set[str]:
    """The stated factors among ``factors`` that any of ``paths`` reads."""
    return {factor for path in paths for factor in factors if _guided_reads_factor(path, factor)}


def _guided_document(package_dir: Path, name: str) -> Mapping[str, Any]:
    """A package document as a mapping, or an empty one when absent or unreadable."""
    try:
        document = yaml.safe_load((Path(package_dir) / name).read_text()) or {}
    except (OSError, yaml.YAMLError):
        return {}
    return document if isinstance(document, Mapping) else {}


def _guided_rule_paths(rule: Any) -> Iterator[str]:
    """The paths an availability rule reads, inline or under ``predicate``."""
    from genesis.information_timing import _predicate_paths

    if not isinstance(rule, Mapping):
        return
    nested = rule.get("predicate")
    source = nested if isinstance(nested, Mapping) else rule
    yield from _predicate_paths(source)


def _guided_domain_factor_reads(domain: Mapping[str, Any], factors: Iterable[str]) -> set[str]:
    """The stated factors a domain rule reads; the guided path builds those."""
    read: set[str] = set()

    def _collect(paths: Iterable[str]) -> None:
        read.update(_guided_path_factors(paths, factors))

    visibility = domain.get("visibility")
    if isinstance(visibility, list | tuple):
        for policy in visibility:
            if not isinstance(policy, Mapping):
                continue
            allow = policy.get("allow")
            if isinstance(allow, list | tuple):
                _collect(str(path) for path in allow)
            available_when = policy.get("available_when")
            if isinstance(available_when, Mapping):
                for rule in available_when.values():
                    _collect(_guided_rule_paths(rule))
    availability = domain.get("availability")
    if isinstance(availability, list | tuple):
        for entry in availability:
            if isinstance(entry, Mapping):
                _collect(_guided_rule_paths(entry.get("available_when")))
    return read


def _guided_factor_readers(
    package_dir: Path, processes: list[Mapping[str, Any]]
) -> tuple[dict[str, set[str]], set[str]]:
    """Attribute every stated-factor read to the process it belongs to.

    Returns the factors each process reads and the factors a domain rule reads.
    A process's trigger, any string in its executor parameters and a use it
    declares are its own reads. A ``measurement_use`` declared by a measurement
    belongs to each non-measurement process consuming what the use's source
    produces; with no such consumer it stays with the declaring measurement.
    """
    from genesis.compiler import _string_values
    from genesis.information_timing import _predicate_paths
    from genesis.measurement import produced_refs

    protocol = _guided_document(package_dir, "protocol.yaml")
    declared = protocol.get("factors")
    factors = (
        [str(item["id"]) for item in declared if isinstance(item, Mapping) and item.get("id")]
        if isinstance(declared, list | tuple)
        else []
    )

    by_id = {str(process.get("id")): process for process in processes if process.get("id")}
    measurements = {
        process_id for process_id, process in by_id.items() if process.get("measurement") is True
    }
    reads: dict[str, set[str]] = {process_id: set() for process_id in by_id}

    def _collect(process_id: str, paths: Iterable[str]) -> None:
        reads.setdefault(process_id, set()).update(_guided_path_factors(paths, factors))

    for process_id, process in by_id.items():
        trigger = process.get("trigger")
        if isinstance(trigger, Mapping) and trigger.get("type") == "condition":
            _collect(process_id, _predicate_paths(trigger.get("predicate")))
        executor = process.get("executor")
        parameters = executor.get("parameters") if isinstance(executor, Mapping) else None
        if isinstance(parameters, Mapping):
            _collect(process_id, _string_values(parameters))
        uses = process.get("measurement_use")
        if not isinstance(uses, list | tuple):
            continue
        for use in uses:
            if not isinstance(use, Mapping):
                continue
            use_factors = _guided_path_factors(_predicate_paths(use.get("when")), factors)
            if not use_factors:
                continue
            if process_id not in measurements:
                reads[process_id].update(use_factors)
                continue
            source = by_id.get(str(use.get("source")))
            refs = produced_refs(source) if source is not None else set()
            consumers = []
            for other_id, other in by_id.items():
                it_inputs = other.get("inputs")
                if other_id in measurements or not isinstance(it_inputs, list | tuple):
                    continue
                if any(str(ref) in refs for ref in it_inputs):
                    consumers.append(other_id)
            if consumers:
                for consumer_id in consumers:
                    reads[consumer_id].update(use_factors)
            else:
                reads[process_id].update(use_factors)

    domain = _guided_document(package_dir, "domain.yaml")
    return reads, _guided_domain_factor_reads(domain, factors)


def _guided_factor_names(factors: Iterable[str]) -> str:
    """The appended sentence naming each qualifying factor once."""
    quoted = [f"'{factor}'" for factor in sorted(factors)]
    if len(quoted) == 1:
        noun, names = "factor", quoted[0]
    else:
        noun = "factors"
        names = ", ".join(quoted[:-1]) + " and " + quoted[-1]
    return _GUIDED_FACTOR_DEPENDENCE_PHRASE.format(noun=noun, names=names)


def _guided_executor_refusal(process: Mapping[str, Any]) -> str | None:
    """Why the guided path cannot build this process's executor, or ``None``.

    The guided path writes no module, binds no ``computational`` entry point and
    supplies no executor at run time, so a process whose executor names or needs
    study code cannot be built from its draft. The four bindings below are that
    set; every other mode is built by the runtime from the package alone. A
    ``deterministic`` process that declares no work is inert but harmless, and
    ``extension`` names code the workspace already registered.
    """
    executor = process.get("executor")
    if not isinstance(executor, Mapping):
        executor = {}
    mode = str(executor.get("mode") or "deterministic")
    if mode == "computational":
        return (
            "its computational executor names an entry point in study code (parameters.entry_point)"
        )
    if mode == "stochastic":
        return "its stochastic executor names a function in study code (parameters.function)"
    if mode != "deterministic":
        return None
    if executor.get("supplied_at_run_time"):
        return (
            "its deterministic executor is marked supplied_at_run_time, and the guided "
            "path supplies no executor at run time"
        )
    declared = []
    if process.get("outputs"):
        declared.append("outputs")
    if process.get("state_effects"):
        declared.append("state effects")
    if declared:
        return (
            "its unmarked deterministic executor produces nothing for the declared "
            + " and ".join(declared)
        )
    return None


def _read_declared_package_bindings(package_dir: Path) -> set[tuple[str, str]]:
    """The bindings the compiler reads from ``package_dir``'s declarations file.

    The bytes are handed to the compiler's own rule, so the openness stage and
    compile can never disagree about which ``package:`` references are bound.
    """
    from genesis.compiler import _DECLARATION_FILE, _declared_package_bindings

    path = Path(package_dir) / _DECLARATION_FILE
    try:
        contents = {_DECLARATION_FILE: path.read_bytes()}
    except OSError:
        contents = {}
    return _declared_package_bindings(contents)


def _agent_builds_from_declared_package_code(
    process: Mapping[str, Any], bindings: set[tuple[str, str]]
) -> bool:
    """Whether an agent session may build this process from declared package code.

    Only a ``computational`` or ``stochastic`` process whose reference has the
    ``package:<module>:<function>`` form and whose pair the declarations file
    binds qualifies; every other executor needs study code in any session.
    """
    executor = process.get("executor")
    if not isinstance(executor, Mapping):
        return False
    mode = str(executor.get("mode") or "deterministic")
    if mode not in {"computational", "stochastic"}:
        return False
    key = "function" if mode == "stochastic" else "entry_point"
    parameters = executor.get("parameters")
    if not isinstance(parameters, Mapping):
        return False
    reference = parameters.get(key)
    if not isinstance(reference, str):
        return False
    parts = reference.split(":")
    if len(parts) != 3 or parts[0] != "package":
        return False
    return (parts[1], parts[2]) in bindings


def guided_needs_study_code_issues(
    package_dir: Path,
    *,
    workflow: WorkflowDefinition,
    stage: WorkflowStage,
    agent_session: bool = False,
) -> list[dict[str, Any]]:
    """List the openness processes whose executor needs study code, one issue each.

    A guided session has no way to bind study code, so approving the stage that
    owns ``/openness`` must refuse every process whose executor is one the
    package cannot build. Both the fresh preview and the unchanged re-approval
    of a marked stage read this function, so they cannot disagree. It is
    deliberately not part of ``StudyAssistant.inspect_package`` or the compiler:
    the agent path still builds these executors.

    An agent session binds code through ``code/declarations.yaml``, so with
    ``agent_session`` true a ``computational`` or ``stochastic`` process whose
    ``package:`` reference that file binds is accepted: compile accepts it too.
    Every other process is refused in either session, with the remedy the
    session can use.
    """
    if "/openness" not in stage.owned_paths:
        return []
    try:
        document = yaml.safe_load((Path(package_dir) / "openness.yaml").read_text()) or {}
    except (OSError, yaml.YAMLError):
        return []
    processes = document.get("processes") if isinstance(document, Mapping) else None
    if not isinstance(processes, list):
        return []
    listed = [process for process in processes if isinstance(process, Mapping)]
    reads, domain_reads = _guided_factor_readers(Path(package_dir), listed)
    bindings = _read_declared_package_bindings(Path(package_dir)) if agent_session else set()
    exempt = {
        str(process.get("id") or "")
        for process in listed
        if agent_session and _agent_builds_from_declared_package_code(process, bindings)
    }
    refused = {
        str(process.get("id") or "")
        for process in listed
        if _guided_executor_refusal(process) is not None
        and str(process.get("id") or "") not in exempt
    }
    readers_by_factor: dict[str, set[str]] = {}
    for process_id, factor_set in reads.items():
        for factor in factor_set:
            readers_by_factor.setdefault(factor, set()).add(process_id)
    named: dict[str, set[str]] = {}
    for factor, factor_readers in readers_by_factor.items():
        if factor in domain_reads or any(reader not in refused for reader in factor_readers):
            continue
        for reader in factor_readers:
            named.setdefault(reader, set()).add(factor)
    issues: list[dict[str, Any]] = []
    for process in listed:
        process_id = str(process.get("id") or "")
        reason = _guided_executor_refusal(process)
        if reason is None or process_id in exempt:
            continue
        if agent_session:
            message = (
                f"process '{process_id}' is not bound to declared package code: {reason}. "
                f"{_AGENT_NEEDS_STUDY_CODE_REMEDY}"
            )
        else:
            message = (
                f"process '{process_id}' cannot be built by the guided path: {reason}; "
                f"{_GUIDED_NEEDS_STUDY_CODE_PHRASE}. Build this study through the "
                "agent path (Part 1 of the README), where the study code can be "
                "written and bound."
            )
        if named.get(process_id):
            message = f"{message} {_guided_factor_names(named[process_id])}"
        issues.append(
            {
                "code": GUIDED_NEEDS_STUDY_CODE,
                "severity": "error",
                "source_file": "openness.yaml",
                "json_pointer": f"/openness/processes/{process_id}/executor",
                "path": f"openness.processes.{process_id}.executor",
                "message": message,
            }
        )
    return issues


_DECLARATION_PARAMETER_NAME = re.compile(r"names parameter '([^']+)'")
_DECLARATION_PARAMETER_ROOTS = ("phase", "actor_ids", "context.data", "inputs", "condition")


def stage_declaration_issues(
    package_dir: Path,
    *,
    stage: WorkflowStage,
    package_provenance: Mapping[str, Any] | None,
) -> list[dict[str, Any]]:
    """The compiler's declaration faults whose fix belongs to this stage.

    The compiler still reports every declaration fault in ``compile_errors``
    and at the final stage; this selects those whose owning stage can clear
    them: a malformed declaration (``DECLARATION_INVALID``) and a bound
    declaration with no ``evidence_refs``, ``assumption`` or ``rationale``
    (``DECLARATION_UNSTATED``) at openness; a declared parameter that none of
    the package's context items, inputs or roots declares, or that the binding
    process's context policy does not allow
    (``DECLARATION_PARAMETER_UNDECLARED``), and a declared read the binding
    process's context policy does not admit (``DECLARATION_READ_UNDECLARED``)
    at domain. The checks themselves stay in ``_validate_declarations``; when
    the rest of the package cannot load, the declaration's shape is still read
    from the closure's bytes and checked, since openness is the stage that
    writes it. The provenance is the stored specification's record, never the
    candidate's copy.
    """
    owns_openness = _stage_owns_section(stage, "/openness")
    owns_domain = _stage_owns_section(stage, "/domain")
    if not owns_openness and not owns_domain:
        return []
    if not (Path(package_dir) / "code" / "declarations.yaml").is_file():
        return []
    from genesis.compiler import (
        StudyCompiler,
        _parse_declaration_entries,
        _validate_declarations,
    )
    from genesis.execution_manifest import build_package_closure

    try:
        closure = build_package_closure(Path(package_dir))
    except (OSError, ValueError):
        return []
    try:
        loaded = StudyCompiler(package_dir, stored=True)._load()
    except (OSError, ValueError):
        if not owns_openness:
            return []
        issues, _declarations, _complete = _parse_declaration_entries(
            closure.contents, package_study_id=None
        )
    else:
        issues = _validate_declarations(loaded, closure.contents, package_provenance)
    return [
        {
            "code": issue.get("code"),
            "path": issue.get("path", ""),
            "source_file": "package",
            "message": issue.get("message", ""),
        }
        for issue in issues
        if _stage_owns_declaration_issue(issue, stage)
    ]


def _stage_owns_section(stage: WorkflowStage, section: str) -> bool:
    """Whether the stage owns ``section``, directly or through a broader path."""
    for owned in stage.owned_paths:
        normalized = _normalized_owned_path(owned)
        if normalized == section:
            return True
        if normalized == "/" or section.startswith(normalized + "/"):
            return True
    return False


def _stage_owns_declaration_issue(issue: Mapping[str, Any], stage: WorkflowStage) -> bool:
    """Whether the fault ``issue`` reports is one this stage's sections decide."""
    code = str(issue.get("code") or "")
    if code in {"DECLARATION_UNSTATED", "DECLARATION_INVALID"}:
        return _stage_owns_section(stage, "/openness")
    message = str(issue.get("message") or "")
    if code == "DECLARATION_READ_UNDECLARED":
        return (
            _stage_owns_section(stage, "/domain")
            and "which process" in message
            and "its context policy does not allow" in message
        )
    if code == "DECLARATION_PARAMETER_UNDECLARED":
        if not _stage_owns_section(stage, "/domain"):
            return False
        if "which the package does not declare" in message:
            match = _DECLARATION_PARAMETER_NAME.search(message)
            if match is None:
                return False
            name = match.group(1)
            if name == "condition" or name.startswith("condition."):
                return False
            if name.startswith(("context.data.", "inputs.")):
                return True
            return not any(
                name == root or name.startswith(f"{root}.") for root in _DECLARATION_PARAMETER_ROOTS
            )
        return "which process" in message and "its context policy does not allow it" in message
    return False


def stage_scoped_issues(
    issues: Iterable[Mapping[str, Any]],
    *,
    workflow: WorkflowDefinition,
    stage: WorkflowStage,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Split an inspection's issues into this stage's errors and its warnings.

    An error whose ``dependency_section`` is a section a *later* stage owns
    cannot be cleared at this stage: the preview shows it as a warning
    ("deferred until the ... stage") and a marked stage's unchanged approval
    must not refuse on it. Both paths read this one function, so they cannot
    disagree about which errors belong to the stage being approved.
    """
    listed = list(issues)
    current_index = next(index for index, item in enumerate(workflow.stages) if item.id == stage.id)
    downstream_sections = {
        path.split("/", 2)[1]
        for later_stage in workflow.stages[current_index + 1 :]
        for path in later_stage.owned_paths
        if path.startswith("/") and len(path.split("/", 2)) > 1
    }
    errors: list[dict[str, Any]] = []
    warnings = [dict(issue) for issue in listed if issue.get("severity") == "warning"]
    for issue in listed:
        if issue.get("severity") != "error":
            continue
        dependency = issue.get("dependency_section")
        if dependency in downstream_sections:
            deferred = dict(issue)
            deferred["severity"] = "warning"
            deferred["message"] = (
                f"{issue.get('message', '')} (deferred until the {dependency} stage)"
            )
            warnings.append(deferred)
        else:
            errors.append(dict(issue))
    return errors, warnings


def write_candidate_prompts(prompt_dir: Path, prompts: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Write a draft's prompts, refusing any that is not text.

    The drafting model may return a prompt as a structured specification --
    objective, inputs, constraints -- rather than as the text a model is sent.
    This wrote it with str(), so a dict repr became the prompt: no {context}
    placeholder, no instruction the schema could be met from, and a model that
    answered blind. The authoring API already refused non-text prompts; the
    draft path now refuses them for the same stated reason, and the error
    blocks approval rather than being discovered in a paid run.
    """
    prompt_dir.mkdir(exist_ok=True)
    errors: list[dict[str, Any]] = []
    for prompt_id, content in prompts.items():
        if len(str(prompt_id)) > 100 or not re.fullmatch(
            r"[a-z][a-z0-9]*(?:-[a-z0-9]+)*", str(prompt_id)
        ):
            # The id becomes a file name; a path in it would write outside prompt_dir.
            errors.append(
                {
                    "code": "PROMPT_ID",
                    "severity": "error",
                    "source_file": "prompts",
                    "json_pointer": "/prompts",
                    "message": (
                        f"prompt id {str(prompt_id)[:80]!r} must be a stable lowercase "
                        "identifier such as 'compose-message'"
                    ),
                }
            )
            continue
        if isinstance(content, str) and content.strip():
            (prompt_dir / f"{prompt_id}.txt").write_text(content)
            continue
        errors.append(
            {
                "code": "PROMPT_CONTENT",
                "severity": "error",
                "source_file": f"prompts/{prompt_id}.txt",
                "json_pointer": f"/prompts/{prompt_id}",
                "message": (
                    f"prompt '{prompt_id}' must be the non-empty text a model is sent, not "
                    f"a {type(content).__name__}; write it as plain text that places context "
                    "with {context} or {context.<path>}"
                ),
            }
        )
    return errors


def _mark_compile_errors(
    errors: list[dict[str, Any]],
    workflow: WorkflowDefinition,
    stage: WorkflowStage,
) -> list[dict[str, Any]]:
    """Mark each compile error with whether it blocks ``stage`` or a later stage clears it.

    The clearing stage is the first of these rules that names a stage: the
    declaration and feedback-policy faults the domain stage clears (criteria 3
    to 6), else the compiler's ``dependency_section``, else the stage owning the
    fault's section, as ``_settled_compile_errors`` reads it. A stage the
    previewed one has already reached does not clear the fault: the error is
    blocking. The mark is derived only from the errors, the workflow and the
    stage, and approval reads none of it.
    """
    order = {item.id: index for index, item in enumerate(workflow.stages)}
    owner_of: dict[str, str] = {}
    for candidate in workflow.stages:
        for owned in candidate.owned_paths:
            section = owned.strip("/")
            if section:
                owner_of.setdefault(section, candidate.id)
    current = order.get(stage.id, len(order))
    marked: list[dict[str, Any]] = []
    for error in errors:
        code = str(error.get("code") or "")
        path = str(error.get("path") or "")
        message = str(error.get("message") or "")
        clearing: str | None = None
        if (
            code in {"DECLARATION_READ_UNDECLARED", "DECLARATION_WRITE_UNDECLARED"}
            and path.endswith(
                (
                    "/reads/states",
                    "/reads/artifacts",
                    "/writes/states",
                    "/writes/artifacts",
                )
            )
            and "which the package does not declare" in message
        ):
            clearing = "domain"
        elif (
            code == "DECLARATION_READ_UNDECLARED"
            and "which process" in message
            and "its context policy does not allow" in message
        ):
            clearing = "domain"
        elif code == "THEORY_FEEDBACK_POLICY_MISSING":
            clearing = "domain"
        elif (
            code == "DECLARATION_PARAMETER_UNDECLARED"
            and "which the package does not declare" in message
            and ("parameter 'context.data." in message or "parameter 'inputs." in message)
        ):
            clearing = "domain"
        else:
            dependency = str(error.get("dependency_section") or "")
            if dependency:
                clearing = owner_of.get(dependency)
            if clearing is None:
                clearing = owner_of.get(_section_of(error))
        entry = {key: value for key, value in error.items() if key != "dependency_section"}
        if clearing is not None and order.get(clearing, -1) > current:
            entry["blocking"] = False
            entry["clears_at"] = clearing
        else:
            entry["blocking"] = True
        marked.append(entry)
    return marked


def _settled_compile_errors(
    errors: list[dict[str, Any]],
    workflow: WorkflowDefinition,
    stage: WorkflowStage,
) -> list[dict[str, Any]]:
    """Compile errors belonging to a layer the researcher has already reached.

    An intermediate package cannot compile: its later layers do not exist yet,
    and the errors saying so are noise. An error in a layer already elicited is
    not noise -- it is a defect that will block the final approval, and it is
    cheapest to fix while that layer is the one in hand.
    """
    order = {item.id: index for index, item in enumerate(workflow.stages)}
    owner_of: dict[str, str] = {}
    for candidate in workflow.stages:
        for owned in candidate.owned_paths:
            section = owned.strip("/")
            if section:
                owner_of.setdefault(section, candidate.id)
    current = order.get(stage.id, len(order))
    settled: list[dict[str, Any]] = []
    for error in errors:
        section = _section_of(error)
        owner = owner_of.get(section)
        if owner is None or order.get(owner, len(order)) > current:
            continue
        settled.append({**error, "owned_by": owner})
    return settled


def _preview_issue(item: Mapping[str, Any]) -> dict[str, Any]:
    """Normalize one inspection issue, keeping where it came from.

    ``source_file`` is what lets a refusal name the layer at fault; dropping it
    produced refusals that blamed the stage being approved for a defect in an
    already-approved one.
    """
    return {
        "code": item.get("code"),
        "path": item.get("json_pointer", item.get("path", "")),
        "source_file": item.get("source_file", ""),
        "message": item.get("message", ""),
    }


def _section_of(error: Mapping[str, Any]) -> str:
    """The canonical section an error belongs to ('openness', 'domain', ...)."""
    source_file = str(error.get("source_file") or "")
    if source_file.endswith(".yaml"):
        stem = source_file[: -len(".yaml")]
        if stem in CANONICAL_SECTIONS:
            return stem
    pointer = str(error.get("path") or "")
    first = pointer.removeprefix("/").split("/", 1)[0]
    return first if first in CANONICAL_SECTIONS else ""


def attribute_specification_error(
    error: Mapping[str, Any],
    workflow: WorkflowDefinition | None,
    stage: WorkflowStage | None,
) -> str:
    """Render a validation error with the stage that owns the offending layer.

    Cross-layer validation runs over the whole package, so approving one stage
    can be refused for a defect in another. Saying only the message left the
    researcher looking for the fault in the wrong layer.
    """
    message = str(error.get("message", "")) or "package validation failed"
    section = _section_of(error)
    if not section or workflow is None:
        return message
    # An error in a section belongs to the stage owning that whole section, not
    # to a stage that owns a sub-path under it: work in the broader stage is
    # what clears a protocol error, even one pointing under /protocol/factors.
    owner = None
    for candidate in workflow.stages:
        if any(owned.rstrip("/") == f"/{section}" for owned in candidate.owned_paths):
            owner = candidate
            break
    if owner is None:
        for candidate in workflow.stages:
            if any(owned.startswith(f"/{section}/") for owned in candidate.owned_paths):
                owner = candidate
                break
    if owner is None:
        return f"{message} [in {section}]"
    if stage is not None and owner.id == stage.id:
        return f"{message} [in {section}, owned by this stage]"
    return (
        f"{message} [in {section}, owned by the '{owner.id}' stage] "
        f"— reopen that stage to change it"
    )


class ElicitationAssistant:
    """Assembles stage-aware requests and validates assistant responses (IEL-008)."""

    def __init__(self, response_schema: dict[str, Any] | None = None) -> None:
        self.response_schema = response_schema

    def assemble_evaluation_request(
        self,
        workflow: WorkflowDefinition,
        stage: WorkflowStage,
        session: ElicitationSession,
        projections: dict[str, str] | None = None,
        checklist_state: dict[str, Any] | None = None,
        pending_answer: str | None = None,
        clarification_state: dict[str, Any] | None = None,
        response_schema: dict[str, Any] | None = None,
        theory_declarations: tuple[Mapping[str, list[str]], Iterable[str]] | None = None,
    ) -> str:
        clarification_state = clarification_state or {}
        schema = self.response_schema if response_schema is None else response_schema
        lines = [
            workflow.instructions_text().strip(),
            "",
            "## Current stage",
            f"{stage.title} — {stage.id}",
            stage.instructions.strip(),
            "",
            "## Stage ambiguity topics",
            ", ".join(stage.ambiguity_topics),
            "",
            "## Simulation-critical decisions",
            _render_critical_decisions(
                stage,
                clarification_state.get("decision_coverage", {}),
            ),
            "",
            "## Clarification budget",
            f"Turns used: {clarification_state.get('turns_used', 0)}",
            (
                "Turns remaining: "
                f"{clarification_state.get('turns_remaining', stage.clarification.max_turns)}"
            ),
            f"Pending researcher turn: {len(session.turns) + 1}",
            "",
            "## Draft target templates",
            _render_templates(stage),
            "",
            "## Registered theory templates",
            _render_theory_templates(workflow, stage),
            "",
            "## Approved upstream projections",
        ]
        projections = projections or {}
        if projections:
            for section, text in projections.items():
                lines.append(f"### {section}\n{text}")
        else:
            lines.append("(none yet)")
        if theory_declarations is not None:
            lines += ["", render_declared_theory_inputs(*theory_declarations)]
        lines += [
            "",
            "## Relevant checklist state",
            _render_checklist(checklist_state or {}, stage.checklist_items),
            "",
            "## Conversation turns (this stage)",
            _render_turns(session, stage.id),
            "",
            "## New researcher answer",
            pending_answer or "(no new answer)",
            "",
            "## Your task",
            (
                "Evaluate the researcher's most recent answer. Decide whether the stage "
                "needs clarification or is ready to draft. If clarifying, ask exactly one "
                "primary question with exactly three editable suggestions for the FIRST "
                "consequential ambiguity. Every ambiguity object MUST include all fields: "
                "id, decision_id, target_paths, question, reason, consequential "
                "(true/false), suggestions (exactly three entries). A blocking ambiguity "
                "must reference a configured required simulation-critical decision and "
                "stay within its target paths. Do not ask about undeclared or optional "
                "details after required decisions are covered. Return a complete "
                "decision_coverage snapshot. When ready_to_draft, assumptions are "
                "allowed as documented closures - never mark genuinely outstanding "
                "ambiguities as assumptions (use the ambiguities field instead). "
                "Never approve anything yourself. Respond with ONLY "
                "the evaluation object itself; do not echo schema metadata such as $schema "
                "or $id, and add no prose."
            ),
            "",
            "## Response schema",
            _json_schema_text(schema or {}),
        ]
        return "\n".join(lines)

    def parse_evaluation(
        self,
        text: str,
        existing_turn_ids: set[int],
        local_map: dict[int, int] | None = None,
        *,
        response_schema: dict[str, Any] | None = None,
    ) -> AssistantEvaluation:
        payload = _extract_json_object(text)
        if payload is None:
            raise ValueError("ASSISTANT_OUTPUT_INVALID: evaluation is not valid JSON")
        evaluation = AssistantEvaluation.model_validate(payload)
        evaluation.validate_turn_references(existing_turn_ids, local_map)
        errors = validate_reply_contract(response_schema or {}, payload, AssistantEvaluation)
        if errors:
            raise ValueError("ASSISTANT_OUTPUT_INVALID: " + "; ".join(errors[:5]))
        return evaluation


DEPENDENCIES_HEADING = "Dependencies openness declares"
MECHANISMS_HEADING = "Mechanisms the domain declares"


def render_declared_theory_inputs(
    dependencies: Mapping[str, list[str]] | None = None,
    mechanisms: Iterable[str] | None = None,
) -> str:
    """Render the two theory sections that say what the package declares.

    The facts come from ``genesis.compiler.read_declared_theory_inputs``; this
    only writes them, so the draft and evaluation requests carry the same
    sections. An empty mapping or iterable writes the "none" form, which is
    also what an unreadable stored package gives.
    """
    declared_dependencies = dependencies or {}
    declared_mechanisms = sorted(set(mechanisms or ()))
    edges = [
        (producer, consumer)
        for consumer, producers in declared_dependencies.items()
        for producer in producers
    ]
    lines = [f"## {DEPENDENCIES_HEADING}"]
    if edges:
        lines += [f"- `{producer} -> {consumer}`" for producer, consumer in edges]
        lines.append(
            "A theory precedence must not restate a listed edge, with or without "
            "`lag_rounds`; a relation about a listed edge is written without an "
            "execution binding, as an annotation."
        )
    else:
        lines.append("(none declared)")
    lines += ["", f"## {MECHANISMS_HEADING}"]
    if declared_mechanisms:
        lines += [f"- `{mechanism}`" for mechanism in declared_mechanisms]
        lines.append(
            "A `mechanism_binding` names one of the listed mechanism ids and never a process id."
        )
    else:
        lines += [
            "(none declared)",
            "A mechanism relation is written without an execution binding, as an annotation.",
        ]
    return "\n".join(lines)


def _render_templates(stage: WorkflowStage) -> str:
    """Render template bodies, not their paths.

    The assistant cannot open files; a path is unusable context. Showing the
    body is what lets a clarification question be asked in the grammar the
    draft will actually have to use.
    """
    if not stage.templates:
        return "(none)"
    sections: list[str] = []
    for key, path in stage.templates.items():
        body = stage.template_texts.get(key, "").rstrip()
        sections.append(f"### template {key} ({path})\n{body}" if body else f"### {key} ({path})")
    return "\n\n".join(sections)


def _render_critical_decisions(stage: WorkflowStage, coverage: dict[str, Any]) -> str:
    if not stage.critical_decisions:
        return "(legacy workflow: no critical decisions declared)"
    return "\n".join(
        (
            f"- {decision.id} [{'required' if decision.required else 'optional'}] "
            f"-> {', '.join(decision.target_paths)}: "
            f"{coverage.get(decision.id, 'unresolved')}\n"
            f"  Question: {decision.question}\n"
            f"  Runtime relevance: {decision.rationale}"
        )
        for decision in stage.critical_decisions
    )


def _render_theory_templates(workflow: WorkflowDefinition, stage: WorkflowStage) -> str:
    if "/theory" not in stage.owned_paths or not workflow.theory_templates:
        return "(not applicable to this stage)"
    sections: list[str] = []
    for template in workflow.theory_templates.values():
        sections.append(
            f"### {template.id}\n"
            f"Required functions: {', '.join(template.functions)}\n"
            + "\n".join(f"- {question}" for question in template.questions)
        )
    return "\n\n".join(sections)


def _extract_json_object(text: str) -> dict[str, Any] | None:
    """Parse a JSON object from assistant text, tolerating markdown fences.

    Models frequently wrap responses in ```json fences or add prose around
    the object; transport leniency here does not relax the strict
    contract validation applied afterwards.
    """
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```[a-zA-Z]*\s*", "", cleaned)
        cleaned = re.sub(r"```\s*$", "", cleaned).strip()
    if not cleaned.startswith("{"):
        start = cleaned.find("{")
        if start < 0:
            return None
        cleaned = cleaned[start:]
    depth = 0
    in_string = False
    escape = False
    for index, char in enumerate(cleaned):
        if in_string:
            if escape:
                escape = False
            elif char == "\\":
                escape = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                try:
                    payload = json.loads(cleaned[: index + 1])
                except json.JSONDecodeError:
                    return None
                if isinstance(payload, dict):
                    # Models sometimes echo schema metadata; strip the envelope
                    # keys at transport level (contract validation stays strict).
                    payload.pop("$schema", None)
                    payload.pop("$id", None)
                    return payload
                return None
    return None


def _json_schema_text(schema: dict[str, Any]) -> str:
    return json.dumps(schema, indent=2, sort_keys=True)


def _resolve_model_ref(node: Any, root: Mapping[str, Any]) -> Any:
    """Follow a local pydantic-schema ``$ref`` for the relaxation walk."""
    seen: set[str] = set()
    while isinstance(node, Mapping) and isinstance(node.get("$ref"), str):
        ref = node["$ref"]
        if not ref.startswith("#/") or ref in seen:
            return node
        seen.add(ref)
        target: Any = root
        for part in ref[2:].split("/"):
            part = part.replace("~1", "/").replace("~0", "~")
            if not isinstance(target, Mapping):
                return node
            target = target.get(part)
        if not isinstance(target, Mapping):
            return node
        node = target
    return node


def _contract_allows_null(schema: Any) -> bool:
    """Whether a JSON schema accepts ``null`` (explicitly, or through a union)."""
    if not isinstance(schema, Mapping):
        return False
    if schema.get("type") == "null":
        return True
    for key in ("anyOf", "oneOf"):
        options = schema.get(key)
        if isinstance(options, list) and any(_contract_allows_null(item) for item in options):
            return True
    return False


def _relaxed_contract(schema: Any, model_node: Any, model_root: Mapping[str, Any]) -> Any:
    """The version schema as a local check on a raw reply.

    The pydantic contract decides which fields are required and nullable: the
    JSON schema can name a field the models default (``Ambiguity.decision_id``
    is ``None`` by default while the bundled contract requires a string), and
    the base accepted a reply that omitted it. Enforcing the projection of the
    dumped model would make the version check stricter than the contract the
    engine actually applies. So the schema is relaxed only where pydantic
    already decides: its required lists shrink to the model's, and a property
    the model allows to be ``None`` also accepts ``null``. Every value
    constraint the version schema carries is kept, which is what distinguishes
    one version's contract from another's.
    """
    model_node = _resolve_model_ref(model_node, model_root)
    if isinstance(schema, Mapping):
        relaxed = dict(schema)
        if isinstance(model_node, Mapping):
            model_required = model_node.get("required")
            if isinstance(relaxed.get("required"), list) and isinstance(model_required, list):
                required = set(model_required)
                relaxed["required"] = [name for name in relaxed["required"] if name in required]
            properties = relaxed.get("properties")
            model_properties = model_node.get("properties")
            if isinstance(properties, Mapping):
                relaxed_properties: dict[str, Any] = {}
                for name, subschema in properties.items():
                    model_subschema = None
                    if isinstance(model_properties, Mapping):
                        model_subschema = model_properties.get(name)
                    child = _relaxed_contract(subschema, model_subschema, model_root)
                    if (
                        model_subschema is not None
                        and _contract_allows_null(_resolve_model_ref(model_subschema, model_root))
                        and not _contract_allows_null(subschema)
                    ):
                        child = {"anyOf": [child, {"type": "null"}]}
                    relaxed_properties[name] = child
                relaxed["properties"] = relaxed_properties
            if "items" in relaxed:
                relaxed["items"] = _relaxed_contract(
                    relaxed["items"], model_node.get("items"), model_root
                )
        for key in ("anyOf", "oneOf", "allOf"):
            options = relaxed.get(key)
            if isinstance(options, list):
                relaxed[key] = [
                    _relaxed_contract(option, model_node, model_root) for option in options
                ]
        return relaxed
    if isinstance(schema, list):
        return [_relaxed_contract(item, model_node, model_root) for item in schema]
    return schema


def validate_reply_contract(
    schema: dict[str, Any],
    payload: Any,
    model: type[BaseModel] | None = None,
) -> list[str]:
    """Check a raw assistant reply against its workflow version's schema.

    The raw payload is what the version contract applies to: validating a
    pydantic dump instead would fill defaults (a ``None`` the contract types as
    a string) and newly refuse a reply the engine's own contract accepts. When
    ``model`` is given, the pydantic contract decides required and nullable
    fields and the schema's other constraints are enforced unchanged.
    """
    if not schema:
        return []
    from genesis.schema_validation import validate_schema

    contract = schema
    if model is not None:
        root = model.model_json_schema()
        contract = _relaxed_contract(schema, root, root)
    return validate_schema(contract, payload)


def _render_checklist(checklist_state: dict[str, Any], items: tuple[str, ...]) -> str:
    lines = []
    for item in items:
        entry = checklist_state.get(item)
        status = entry.get("status") if isinstance(entry, dict) else "unresolved"
        lines.append(f"- {item}: {status}")
    return "\n".join(lines)


def _render_turns(session: ElicitationSession, stage_id: str | None = None) -> str:
    lines = []
    for turn in session.turns:
        if stage_id is not None and turn.stage_id != stage_id:
            continue
        lines.append(f"turn {turn.id} question: {turn.question}")
        lines.append(f"turn {turn.id} answer ({turn.response_mode}): {turn.answer or ''}")
        evaluation = turn.evaluation or {}
        decision_ids = [
            str(item.get("decision_id"))
            for item in evaluation.get("decision_coverage", [])
            if isinstance(item, dict) and item.get("decision_id")
        ]
        if decision_ids:
            lines.append(f"turn {turn.id} evaluated decisions: {', '.join(decision_ids)}")
    return "\n".join(lines)


COMPLETION_REQUIREMENTS = {
    "required_checklist_complete": "checklist_complete",
    "no_consequential_ambiguity": "no_consequential_ambiguity",
    "canonical_schema_valid": "canonical_schema_valid",
}


def completion_checks(
    *,
    checklist_state: dict[str, str],
    checklist_items: tuple[str, ...],
    any_consequential_ambiguity: bool,
    canonical_errors: list[dict[str, Any]],
) -> dict[str, bool]:
    """Compute generic completion flags for a stage (IEL-023)."""
    required = [
        item
        for item in checklist_items
        if checklist_state.get(item) not in {"complete", "not_applicable"}
    ]
    return {
        "checklist_complete": not required,
        "no_consequential_ambiguity": not any_consequential_ambiguity,
        "canonical_schema_valid": not canonical_errors,
    }


def require_completion_rules(
    stage: WorkflowStage,
    checks: dict[str, bool],
) -> list[str]:
    """Execute the stage's configured completion rules generically."""
    failures: list[str] = []
    for rule in stage.completion_rules:
        requirement = COMPLETION_REQUIREMENTS.get(rule.rule)
        if requirement is None:
            raise ValueError(f"WORKFLOW_INVALID: unknown completion rule '{rule.rule}'")
        if not checks[requirement]:
            failures.append(rule.rule)
    return failures


class WorkflowRegistry:
    """Discovers workflow packages, validates them, and serves immutable definitions."""

    def __init__(
        self,
        root: str | Path,
        checklist_ids: set[str] | None = None,
    ) -> None:
        self.root = Path(root)
        self.checklist_ids = (
            set(checklist_ids) if checklist_ids is not None else known_checklist_ids()
        )
        # The latest definition per id; the listing and the "start a new
        # session" path both read this, and a kept version never appears here.
        self._definitions: dict[str, WorkflowDefinition] = {}
        # Every definition the registry holds, kept versions included, keyed by
        # exactly what a session records: its workflow id and version.
        self._versions: dict[tuple[str, str], WorkflowDefinition] = {}
        self._load_all()

    def _load_all(self) -> None:
        if not self.root.is_dir():
            return
        package_dirs: list[Path] = []
        if (self.root / "workflow.yaml").is_file():
            package_dirs.append(self.root)
        for manifest_path in sorted(self.root.glob("*/workflow.yaml")):
            if manifest_path.parent == self.root:
                continue
            package_dirs.append(manifest_path.parent)
        for package_dir in package_dirs:
            self._load_package_with_versions(package_dir)

    def _load_package_with_versions(self, package_dir: Path) -> None:
        definition = self._load_package(package_dir)
        if definition.id in self._definitions:
            raise ValueError(
                f"WORKFLOW_INVALID: duplicate workflow id '{definition.id}' in {self.root}"
            )
        self._register(definition)
        self._definitions[definition.id] = definition
        versions_dir = package_dir / "versions"
        if not versions_dir.is_dir():
            return
        for version_dir in sorted(path for path in versions_dir.iterdir() if path.is_dir()):
            manifest_path = version_dir / "workflow.yaml"
            if not manifest_path.is_file():
                raise ValueError(
                    f"WORKFLOW_INVALID: kept version '{version_dir}' has no workflow.yaml"
                )
            kept = self._load_package(version_dir, require_response_schemas=True)
            if kept.id != definition.id:
                raise ValueError(
                    f"WORKFLOW_INVALID: kept version '{version_dir}' declares id "
                    f"'{kept.id}', not its package's id '{definition.id}'"
                )
            if kept.version != version_dir.name:
                raise ValueError(
                    f"WORKFLOW_INVALID: kept version '{version_dir}' declares version "
                    f"'{kept.version}', not its directory's name"
                )
            self._register(kept)

    def _register(self, definition: WorkflowDefinition) -> None:
        key = (definition.id, definition.version)
        if key in self._versions:
            raise ValueError(
                f"WORKFLOW_INVALID: duplicate workflow '{definition.id}' "
                f"version '{definition.version}'"
            )
        self._versions[key] = definition

    @staticmethod
    def _validate_owned_path_order(workflow: WorkflowDefinition) -> None:
        """Refuse a stage that lists a protected sub-path before its own paths.

        A workflow may give one stage a path under another stage's section.  The
        projection emits a stage's owned paths in declaration order, so a
        sub-path listed before the stage's other owned paths would show that
        sub-path's heading first.  The declaration is refused by name instead of
        being reordered silently.
        """
        protected = _protected_sub_paths(workflow)
        for stage in workflow.stages:
            first_protected: str | None = None
            for owned in stage.owned_paths:
                normalized = _normalized_owned_path(owned)
                if normalized in protected:
                    if first_protected is None:
                        first_protected = normalized
                    continue
                if first_protected is None:
                    continue
                broader, broader_owner = protected[first_protected]
                raise ValueError(
                    f"WORKFLOW_STAGE_INVALID: stage '{stage.id}' in workflow "
                    f"'{workflow.id}' version '{workflow.version}' lists protected "
                    f"sub-path '{first_protected}' before its own path '{normalized}'; "
                    f"'{first_protected}' lies under '{broader}', owned by stage "
                    f"'{broader_owner}', and must follow the stage's other owned paths"
                )

    def _load_package(
        self, package_dir: Path, *, require_response_schemas: bool = False
    ) -> WorkflowDefinition:
        manifest = yaml.safe_load((package_dir / "workflow.yaml").read_text())
        if not isinstance(manifest, dict):
            raise ValueError("WORKFLOW_INVALID: workflow.yaml must be a mapping")
        stage_ids = tuple(str(item) for item in manifest.get("stages", ()))
        if len(set(stage_ids)) != len(stage_ids):
            raise ValueError(f"WORKFLOW_INVALID: duplicate stage ids in {package_dir}")
        stages: list[WorkflowStage] = []
        for stage_id in stage_ids:
            stage_path = None
            for pattern in (
                f"{stage_id}.yaml",
                f"*-{stage_id}.yaml",
                f"*{stage_id}*.yaml",
            ):
                candidates = sorted((package_dir / "stages").glob(pattern))
                if candidates:
                    stage_path = candidates[0]
                    break
            if stage_path is None:
                raise ValueError(
                    f"WORKFLOW_STAGE_INVALID: missing stage file for '{stage_id}' in {package_dir}"
                )
            data = yaml.safe_load(stage_path.read_text())
            if not isinstance(data, dict):
                raise ValueError(f"WORKFLOW_STAGE_INVALID: {stage_path} must be a mapping")
            stage = self._validate_stage(WorkflowStage.model_validate(data), package_dir)
            stages.append(stage)
        self._validate_dependencies(tuple(stages))
        invalidation_raw = manifest.get("invalidation", {})
        invalidation: dict[str, tuple[str, ...]] = {}
        for key, targets in invalidation_raw.items():
            if key not in CANONICAL_SECTIONS:
                raise ValueError(f"WORKFLOW_INVALID: undeclared invalidation key '{key}'")
            targets = tuple(str(item) for item in targets)
            for target in targets:
                if target not in CANONICAL_SECTIONS:
                    raise ValueError(f"WORKFLOW_INVALID: undeclared invalidation target '{target}'")
            invalidation[key] = targets
        instructions = ""
        instructions_path = manifest.get("instructions") or "instructions.md"
        if instructions_path:
            instructions_file = package_dir / str(instructions_path)
            if not instructions_file.is_file():
                raise ValueError(f"WORKFLOW_INVALID: missing instructions file {instructions_file}")
            instructions = instructions_file.read_text()
        theory_templates = self._load_theory_templates(package_dir, manifest)
        definition = WorkflowDefinition(
            id=str(manifest.get("id")),
            version=str(manifest.get("version", "1.0")),
            title=str(manifest.get("title", "")),
            instructions=instructions,
            instructions_path=str(instructions_path),
            session_persistence=cast(Any, str(manifest.get("session_persistence", "memory"))),
            stages=tuple(stages),
            invalidation=invalidation,
            theory_templates=theory_templates,
            response_schemas=self._load_response_schemas(
                package_dir, required=require_response_schemas
            ),
        )
        self._validate_owned_path_order(definition)
        return definition

    @staticmethod
    def _load_response_schemas(package_dir: Path, *, required: bool) -> dict[str, dict[str, Any]]:
        """Load a package's response contracts, which a kept version must carry.

        A top-level package that has no ``schemas/`` keeps today's fallback: its
        requests and validation fall back to the pydantic contracts alone, as
        the repository's test workflows behave. A kept version must be
        self-contained, because it is the whole record of what its sessions run
        against; a missing or malformed contract is refused at load.
        """
        schemas: dict[str, dict[str, Any]] = {}
        for name in RESPONSE_SCHEMA_NAMES:
            path = package_dir / "schemas" / name
            if not path.is_file():
                if required:
                    raise ValueError(
                        f"WORKFLOW_INVALID: kept version '{package_dir.name}' is missing "
                        f"response schema 'schemas/{name}'"
                    )
                continue
            try:
                payload = json.loads(path.read_text())
            except (OSError, json.JSONDecodeError) as exc:
                if required:
                    raise ValueError(
                        f"WORKFLOW_INVALID: kept version '{package_dir.name}' has an invalid "
                        f"response schema 'schemas/{name}': {exc}"
                    ) from exc
                continue
            if not isinstance(payload, dict):
                if required:
                    raise ValueError(
                        f"WORKFLOW_INVALID: kept version '{package_dir.name}' response schema "
                        f"'schemas/{name}' must be a JSON object"
                    )
                continue
            schemas[name] = payload
        return schemas

    @staticmethod
    def _validate_dependencies(stages: tuple[WorkflowStage, ...]) -> None:
        stage_ids = {stage.id for stage in stages}
        graph = {stage.id: tuple(stage.depends_on) for stage in stages}
        for stage in stages:
            for dependency in stage.depends_on:
                if dependency not in stage_ids:
                    raise ValueError(
                        f"WORKFLOW_INVALID: unknown dependency '{dependency}' for stage "
                        f"'{stage.id}'"
                    )
                if dependency == stage.id:
                    raise ValueError(
                        f"WORKFLOW_INVALID: dependency cycle includes stage '{stage.id}'"
                    )
        visiting: set[str] = set()
        visited: set[str] = set()

        def _visit(stage_id: str) -> None:
            if stage_id in visiting:
                raise ValueError(f"WORKFLOW_INVALID: dependency cycle includes stage '{stage_id}'")
            if stage_id in visited:
                return
            visiting.add(stage_id)
            for dependency in graph[stage_id]:
                _visit(dependency)
            visiting.remove(stage_id)
            visited.add(stage_id)

        for stage in stages:
            _visit(stage.id)
        positions = {stage.id: index for index, stage in enumerate(stages)}
        for stage in stages:
            for dependency in stage.depends_on:
                if positions[dependency] >= positions[stage.id]:
                    raise ValueError(
                        f"WORKFLOW_INVALID: dependency '{dependency}' must precede stage "
                        f"'{stage.id}'"
                    )

    @staticmethod
    def _load_theory_templates(
        package_dir: Path, manifest: dict[str, Any]
    ) -> dict[str, TheoryTemplate]:
        configured = manifest.get("theory_templates")
        if configured is None:
            return {}
        template_dir = package_dir / str(configured)
        if not template_dir.is_dir():
            raise ValueError(f"WORKFLOW_INVALID: missing theory template directory '{configured}'")
        templates: dict[str, TheoryTemplate] = {}
        for path in sorted(template_dir.glob("*.yaml")):
            payload = yaml.safe_load(path.read_text())
            if not isinstance(payload, dict):
                raise ValueError(f"WORKFLOW_INVALID: theory template {path} must be a mapping")
            template = TheoryTemplate.model_validate(payload)
            if template.id != path.stem:
                raise ValueError(
                    f"WORKFLOW_INVALID: theory template id '{template.id}' does not match "
                    f"file '{path.name}'"
                )
            if template.id in templates:
                raise ValueError(f"WORKFLOW_INVALID: duplicate theory template '{template.id}'")
            templates[template.id] = template
        return templates

    def _validate_stage(self, stage: WorkflowStage, package_dir: Path) -> WorkflowStage:
        for owned in stage.owned_paths:
            if not owned.startswith("/"):
                raise ValueError(
                    f"WORKFLOW_STAGE_INVALID: owned path '{owned}' must start with '/'"
                )
        for item_id in stage.checklist_items:
            if item_id not in self.checklist_ids:
                raise ValueError(f"WORKFLOW_STAGE_INVALID: unknown checklist id '{item_id}'")
        decision_ids = [decision.id for decision in stage.critical_decisions]
        if len(set(decision_ids)) != len(decision_ids):
            raise ValueError(
                f"WORKFLOW_STAGE_INVALID: duplicate critical decision id in '{stage.id}'"
            )
        for decision in stage.critical_decisions:
            if not decision.question.strip() or not decision.rationale.strip():
                raise ValueError(
                    f"WORKFLOW_STAGE_INVALID: critical decision '{decision.id}' needs "
                    "a question and rationale"
                )
            if decision.required and not decision.target_paths:
                raise ValueError(
                    f"WORKFLOW_STAGE_INVALID: required critical decision "
                    f"'{decision.id}' needs target paths"
                )
            for target in decision.target_paths:
                if not any(
                    target == owned or target.startswith(owned + "/") for owned in stage.owned_paths
                ):
                    raise ValueError(
                        f"WORKFLOW_STAGE_INVALID: critical decision '{decision.id}' target "
                        f"'{target}' is outside owned paths"
                    )
            if decision.default_value is not None and not decision.default_allowed:
                raise ValueError(
                    f"WORKFLOW_STAGE_INVALID: critical decision '{decision.id}' declares "
                    "a default without default_allowed"
                )
        for rule in stage.completion_rules:
            if rule.rule not in WORKFLOW_COMPLETION_RULES:
                raise ValueError(f"WORKFLOW_STAGE_INVALID: unknown completion rule '{rule.rule}'")
        template_texts: dict[str, str] = {}
        for key, template_path in stage.templates.items():
            resolved = package_dir / template_path
            if not resolved.is_file():
                raise ValueError(f"WORKFLOW_STAGE_INVALID: missing template file '{template_path}'")
            template_texts[key] = resolved.read_text()
        return stage.model_copy(update={"template_texts": template_texts})

    def get(self, workflow_id: str, version: str | None = None) -> WorkflowDefinition:
        """Serve the latest definition, or exactly the version a session recorded.

        A version the registry does not hold is refused by name, before anything
        a caller would do with the definition: a session must never be routed to
        whatever package the root happens to point at now.
        """
        if version is None:
            try:
                definition = self._definitions[workflow_id]
            except KeyError as exc:
                raise NotFoundError(f"WORKFLOW_INVALID: unknown workflow '{workflow_id}'") from exc
            return definition.model_copy(deep=True)
        try:
            definition = self._versions[(workflow_id, version)]
        except KeyError:
            # A session names the version it recorded; if its whole package has
            # since gone, that version is not held either, and the refusal still
            # has to name it instead of reporting a workflow the caller knew.
            held = ", ".join(self.versions_held(workflow_id)) or "(none)"
            raise ValueError(
                f"WORKFLOW_VERSION_UNKNOWN: workflow '{workflow_id}' version "
                f"'{version}' is not held; held versions: {held}"
            ) from None
        return definition.model_copy(deep=True)

    def versions_held(self, workflow_id: str) -> tuple[str, ...]:
        return tuple(
            sorted(version for (held_id, version) in self._versions if held_id == workflow_id)
        )

    def list(self) -> list[WorkflowDefinition]:
        return [definition.model_copy(deep=True) for definition in self._definitions.values()]

    def theory_templates(self) -> dict[str, dict[str, Any]]:
        # Compile-time templates stay the latest version's: a kept version is a
        # session's record, not a second set of site-wide theory functions.
        result: dict[str, dict[str, Any]] = {}
        for definition in self._definitions.values():
            for template_id, template in definition.theory_templates.items():
                if template_id in result:
                    raise ValueError(
                        f"WORKFLOW_INVALID: duplicate theory template '{template_id}' "
                        "across workflow packages"
                    )
                result[template_id] = template.model_dump(mode="json")
        return result


class Suggestion(BaseModel):
    model_config = ConfigDict(extra="forbid")
    label: str
    value: str


class EvidenceClaim(BaseModel):
    model_config = ConfigDict(extra="forbid")
    claim: str
    source_turns: tuple[int, ...] = ()


class Ambiguity(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: StableId
    decision_id: StableId | None = None
    target_paths: tuple[str, ...] = ()
    question: str
    reason: str
    consequential: bool = True
    suggestions: tuple[Suggestion, ...] = ()

    @model_validator(mode="after")
    def _check_suggestion_count(self) -> Ambiguity:
        if self.consequential and len(self.suggestions) != 3:
            raise ValueError(
                f"ASSISTANT_OUTPUT_INVALID: consequential ambiguity '{self.id}' "
                "must carry exactly three suggestions"
            )
        return self


class ChecklistUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    item_id: StableId
    proposed_status: Literal["unresolved", "partial", "complete", "not_applicable"]


class DecisionCoverage(BaseModel):
    model_config = ConfigDict(extra="forbid")
    decision_id: StableId
    status: Literal["unresolved", "covered", "defaulted"]
    evidence_turns: tuple[int, ...] = ()


class AssistantEvaluation(BaseModel):
    """Typed assistant evaluation of a researcher answer (IEL-008)."""

    model_config = ConfigDict(extra="forbid")
    status: Literal["needs_clarification", "ready_to_draft"]
    summary: str
    evidence: tuple[EvidenceClaim, ...] = ()
    assumptions: tuple[str, ...] = ()
    ambiguities: tuple[Ambiguity, ...] = ()
    decision_coverage: tuple[DecisionCoverage, ...] = ()
    checklist_updates: tuple[ChecklistUpdate, ...] = ()

    @model_validator(mode="after")
    def _check_shape(self) -> AssistantEvaluation:
        if self.status == "needs_clarification" and not self.ambiguities:
            raise ValueError(
                "ASSISTANT_OUTPUT_INVALID: needs_clarification requires at least one ambiguity"
            )
        if self.status == "ready_to_draft" and any(
            ambiguity.consequential for ambiguity in self.ambiguities
        ):
            raise ValueError(
                "ASSISTANT_OUTPUT_INVALID: ready_to_draft must not carry consequential ambiguity"
            )
        # Note: assumptions ARE allowed on ready_to_draft - they are documented
        # closures (the patch path requires "evidence or listed assumptions"), and
        # routine model emissions (e.g. assumed defaults) must not block approval.
        # Genuinely unresolved status is carried by ambiguities, which are
        # consequential-blocked above.
        return self

    def validate_turn_references(
        self, existing_turn_ids: set[int], local_map: dict[int, int] | None = None
    ) -> None:
        local_map = local_map or {}
        for claim in self.evidence:
            normalized: list[int] = []
            for turn in claim.source_turns:
                if turn in existing_turn_ids:
                    normalized.append(turn)
                elif turn in local_map:
                    normalized.append(local_map[turn])
                else:
                    raise ValueError(
                        f"ASSISTANT_EVIDENCE_INVALID: evidence cites unknown turn {turn}"
                    )
            claim.source_turns = tuple(sorted(set(normalized)))

    def validate_decisions(
        self,
        stage: WorkflowStage,
        existing_turn_ids: set[int],
        local_map: dict[int, int] | None = None,
    ) -> None:
        """Validate that assistant uncertainty is bounded by workflow decisions."""
        local_map = local_map or {}
        self.validate_turn_references(existing_turn_ids, local_map)
        for coverage in self.decision_coverage:
            normalized = []
            for turn in coverage.evidence_turns:
                if turn in existing_turn_ids:
                    normalized.append(turn)
                elif turn in local_map:
                    normalized.append(local_map[turn])
                else:
                    raise ValueError(
                        "ASSISTANT_EVIDENCE_INVALID: decision coverage cites unknown turns "
                        + ", ".join(
                            str(item)
                            for item in sorted(
                                set(coverage.evidence_turns) - existing_turn_ids - set(local_map)
                            )
                        )
                    )
            coverage.evidence_turns = tuple(sorted(set(normalized)))
        configured = {decision.id: decision for decision in stage.critical_decisions}
        seen: set[str] = set()
        statuses: dict[str, str] = {}
        for coverage in self.decision_coverage:
            if coverage.decision_id in seen:
                raise ValueError(
                    f"ASSISTANT_DECISION_INVALID: duplicate coverage for '{coverage.decision_id}'"
                )
            seen.add(coverage.decision_id)
            decision = configured.get(coverage.decision_id)
            if decision is None:
                raise ValueError(
                    f"ASSISTANT_DECISION_INVALID: undeclared decision '{coverage.decision_id}'"
                )
            if coverage.status == "covered" and not coverage.evidence_turns:
                raise ValueError(
                    "ASSISTANT_DECISION_INVALID: covered decision "
                    f"'{coverage.decision_id}' requires researcher evidence"
                )
            if coverage.status == "defaulted" and not decision.default_allowed:
                raise ValueError(
                    "ASSISTANT_DECISION_INVALID: decision "
                    f"'{coverage.decision_id}' does not allow a default"
                )

            statuses[coverage.decision_id] = coverage.status

        consequential = [item for item in self.ambiguities if item.consequential]
        if self.status == "needs_clarification" and len(consequential) != 1:
            raise ValueError(
                "ASSISTANT_DECISION_INVALID: ordinary clarification requires exactly "
                "one consequential decision ambiguity"
            )
        remaining_required = {
            decision.id
            for decision in stage.critical_decisions
            if decision.required and statuses.get(decision.id) not in {"covered", "defaulted"}
        }
        for ambiguity in consequential:
            decision = configured.get(str(ambiguity.decision_id or ""))
            if decision is None:
                raise ValueError(
                    "ASSISTANT_DECISION_INVALID: undeclared decision "
                    f"'{ambiguity.decision_id or ambiguity.id}'"
                )
            if not decision.required:
                raise ValueError(
                    "ASSISTANT_DECISION_INVALID: optional decision "
                    f"'{decision.id}' cannot block clarification"
                )
            if not ambiguity.target_paths:
                raise ValueError(
                    "ASSISTANT_DECISION_INVALID: ambiguity for decision "
                    f"'{decision.id}' requires target paths"
                )
            outside = [path for path in ambiguity.target_paths if path not in decision.target_paths]
            if outside:
                raise ValueError(
                    "ASSISTANT_DECISION_INVALID: ambiguity targets outside decision "
                    f"'{decision.id}': {', '.join(outside)}"
                )
            if remaining_required and decision.id not in remaining_required:
                raise ValueError(
                    "ASSISTANT_DECISION_INVALID: cannot ask again about already covered "
                    f"decision '{decision.id}' while required decisions remain unresolved"
                )

        if self.status == "ready_to_draft":
            if remaining_required:
                raise ValueError(
                    "ASSISTANT_DECISION_INVALID: required decisions remain unresolved: "
                    + ", ".join(sorted(remaining_required))
                )

    @property
    def next_question(self) -> str | None:
        for ambiguity in self.ambiguities:
            if ambiguity.consequential:
                return ambiguity.question
        return None

    @property
    def next_suggestions(self) -> tuple[Suggestion, ...]:
        for ambiguity in self.ambiguities:
            if ambiguity.consequential:
                return ambiguity.suggestions
        return ()


class SpecificationPatchOperation(BaseModel):
    model_config = ConfigDict(extra="forbid")
    op: Literal["add", "replace", "remove"]
    path: str
    value: Any = None


class SpecificationPatchEvidence(BaseModel):
    model_config = ConfigDict(extra="forbid")
    target: str
    source_turns: tuple[int, ...] = ()


class SpecificationPatchAssumption(BaseModel):
    model_config = ConfigDict(extra="forbid")
    target: str
    statement: str


def covers_operation(target: str, operation_path: str) -> bool:
    """Whether an evidence or assumption target covers an operation path.

    A target covers an operation when it is the same path, below it, or above
    it. An empty or root target covers nothing: ``"".rstrip("/") + "/"`` and
    ``"/".rstrip("/") + "/"`` are both ``"/"``, which would match every path.
    """
    if not target.strip("/"):
        return False
    return (
        target == operation_path
        or target.startswith(operation_path.rstrip("/") + "/")
        or operation_path.startswith(target.rstrip("/") + "/")
    )


class SpecificationPatch(BaseModel):
    """Field-level, evidence-linked patch proposal (IEL-020..IEL-022)."""

    model_config = ConfigDict(extra="forbid")
    stage_id: StableId
    base_specification_version: int
    operations: tuple[SpecificationPatchOperation, ...]
    evidence: tuple[SpecificationPatchEvidence, ...] = ()
    assumptions: tuple[SpecificationPatchAssumption, ...] = ()
    unresolved_questions: tuple[str, ...] = ()
    affected_checklist_items: tuple[StableId, ...] = ()

    def validate_turn_references(
        self, existing_turn_ids: set[int], local_map: dict[int, int] | None = None
    ) -> None:
        local_map = local_map or {}
        for item in self.evidence:
            normalized: list[int] = []
            for turn in item.source_turns:
                if turn in existing_turn_ids:
                    normalized.append(turn)
                elif turn in local_map:
                    normalized.append(local_map[turn])
                else:
                    raise ValueError(f"ASSISTANT_EVIDENCE_INVALID: patch cites unknown turn {turn}")
            item.source_turns = tuple(sorted(set(normalized)))

    def validate_owned_paths(self, owned_paths: tuple[str, ...]) -> None:
        for operation in self.operations:
            owned = any(
                operation.path == path or operation.path.startswith(path.rstrip("/") + "/")
                for path in owned_paths
            )
            if not owned:
                raise ValueError(
                    f"PATCH_PATH_FORBIDDEN: operation path '{operation.path}' is "
                    "outside the stage's owned paths"
                )

    def validate_checklist_items(self, checklist_items: tuple[str, ...]) -> None:
        allowed = set(checklist_items)
        unknown = [item for item in self.affected_checklist_items if item not in allowed]
        if unknown:
            raise ValueError(
                "ASSISTANT_OUTPUT_INVALID: unknown or unowned checklist item(s): "
                + ", ".join(unknown)
            )

    def validate_base_version(self, current_version: int) -> None:
        if self.base_specification_version != current_version:
            raise ValueError(
                f"PATCH_BASE_STALE: patch targets version "
                f"{self.base_specification_version}, current is {current_version}"
            )

    def validate_evidence(self) -> None:
        """IEL-022/023: consequential values carry evidence or explicit assumptions."""
        if not self.operations:
            return
        if not self.evidence and not self.assumptions:
            raise ValueError(
                "ASSISTANT_EVIDENCE_INVALID: operations need evidence or listed assumptions"
            )
        operation_paths = [operation.path for operation in self.operations]

        for item in self.evidence:
            if not any(covers_operation(item.target, path) for path in operation_paths):
                raise ValueError(
                    f"ASSISTANT_EVIDENCE_INVALID: evidence target '{item.target}' "
                    "does not correspond to any patch operation"
                )
        for assumption in self.assumptions:
            if not any(covers_operation(assumption.target, path) for path in operation_paths):
                raise ValueError(
                    f"ASSISTANT_EVIDENCE_INVALID: assumption target '{assumption.target}' "
                    "does not correspond to any patch operation"
                )
        for path in operation_paths:
            covered = any(covers_operation(item.target, path) for item in self.evidence) or any(
                covers_operation(assumption.target, path) for assumption in self.assumptions
            )
            if not covered:
                raise ValueError(
                    f"ASSISTANT_EVIDENCE_INVALID: uncovered operation '{path}' needs "
                    "supporting turns or an operation-scoped assumption"
                )


class ElicitationTurn(BaseModel):
    """One immutable conversation turn (IEL-004..IEL-007)."""

    model_config = ConfigDict(extra="forbid")
    id: int
    stage_id: str
    question: str
    suggestions: tuple[tuple[str, str], ...] = ()  # (label, value)
    answer: str | None = None
    response_mode: Literal["suggested", "edited", "free_form"] = "free_form"
    evaluation: dict[str, Any] | None = None
    provider: str | None = None
    model: str | None = None
    # Who recorded this turn. ``None`` for every turn saved before agent mode.
    recorded_by: str | None = None
    created_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())


class StageProgress(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str
    status: Literal[
        "not_started",
        "clarifying",
        "limit_reached",
        "draft_ready",
        "awaiting_approval",
        "approved",
        "needs_review",
        "cancelled",
    ] = "not_started"
    turn_count: int = 0
    decision_coverage: dict[str, Literal["unresolved", "covered", "defaulted"]] = Field(
        default_factory=dict
    )
    limit_reached: bool = False
    review_mode: bool = False
    asked_questions: list[str] = Field(default_factory=list)
    deferred_questions: list[str] = Field(default_factory=list)
    accepted_revision: int | None = None
    accepted_summary: str | None = None


class ElicitationSession(BaseModel):
    model_config = ConfigDict(extra="forbid")
    session_id: str
    specification_id: str
    workflow_id: str
    workflow_version: str
    model_profile_id: str
    researcher_id: str
    # The session's mode. A session saved before agent mode loads as guided,
    # with no agent, because the defaults are the guided values.
    mode: Literal["guided", "agent"] = "guided"
    agent_id: str | None = None
    # Every change of mode, in order: ``from``, ``to``, ``agent_id`` (the agent
    # entering agent mode, or the one leaving it), ``requested_by``, the
    # ``stage_id`` current at the change, and ``at``. The empty default loads
    # sessions saved before the field existed.
    mode_changes: list[dict[str, Any]] = Field(default_factory=list)
    current_stage: str
    status: Literal[
        "active",
        "awaiting_answer",
        "awaiting_approval",
        "revision_requested",
        "completed",
        "cancelled",
    ] = "awaiting_answer"
    base_specification_version: int
    current_question: str = ""
    current_suggestions: tuple[tuple[str, str], ...] = ()
    stages: dict[str, StageProgress] = Field(default_factory=dict)
    turns: list[ElicitationTurn] = Field(default_factory=list)
    pending_patch: dict[str, Any] | None = None
    pending_preview: dict[str, Any] | None = None
    # The agent that submitted ``pending_patch`` as a proposal, or None when the
    # pending patch is the researcher's edit or the model's draft. Every path
    # that sets or clears the pending patch clears this with it.
    pending_proposed_by: str | None = None
    # A pending draft kept across an upstream reopen, keyed by its own stage. It
    # is restored, and removed from here, by the advance that makes that stage
    # current again. The empty default loads sessions saved before the field.
    kept_drafts: dict[str, dict[str, Any]] = Field(default_factory=dict)
    last_assistant_attempts: list[dict[str, Any]] = Field(default_factory=list)
    invalidations: list[dict[str, Any]] = Field(default_factory=list)
    created_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    updated_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())

    @property
    def turn_ids(self) -> set[int]:
        return {turn.id for turn in self.turns}


class ElicitationSessionStore:
    """Sessions with atomic JSON persistence and shared local-process locks.

    Two locks keep the two jobs the old single lock did apart. The state lock
    guards one read or write of the session file and is held only briefly. The
    mutation lock serializes a whole ``run_idempotent`` call -- its idempotency
    check, its mutation (which may include an assistant model call), and its
    idempotency record. A read takes only the state lock, so it returns the last
    saved session while a model call is in flight instead of waiting for it.
    """

    def __init__(self, path: Path | None = None) -> None:
        self._sessions: dict[str, ElicitationSession] = {}
        self._idempotency: OrderedDict[tuple[str, str], tuple[str, dict[str, Any]]] = OrderedDict()
        self._idempotency_limit = 128
        self._state_lock = threading.RLock()
        self._state_depth = 0
        self._mutation_lock = threading.RLock()
        self._mutation_depth = 0
        self._path = path
        with self._state_access():
            pass
        with self._mutation_access():
            pass

    def _reload(self) -> None:
        if self._path is not None and self._path.exists():
            saved = json.loads(self._path.read_text())
            self._sessions = {
                key: ElicitationSession.model_validate(value)
                for key, value in saved["sessions"].items()
            }
            self._idempotency.clear()
            for session_id, key, digest, result in saved.get("idempotency", []):
                self._idempotency[(session_id, key)] = (digest, result)

    @contextmanager
    def _state_access(self) -> Iterator[None]:
        """Take the state lock briefly and reload the saved file under it.

        Lock a stable sidecar, not the JSON inode replaced by atomic saves. The
        nested case keeps one outer read or write from re-locking and reloading.
        """
        with self._state_lock:
            if self._state_depth or self._path is None:
                yield
                return
            self._path.parent.mkdir(parents=True, exist_ok=True)
            lock_path = self._path.with_name(self._path.name + ".lock")
            with lock_path.open("a+b") as lock_file:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
                self._state_depth += 1
                try:
                    self._reload()
                    yield
                finally:
                    self._state_depth -= 1
                    fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)

    @contextmanager
    def _mutation_access(self) -> Iterator[None]:
        """Serialize one mutation, including its idempotency check and record.

        The lock spans the caller's model call deliberately: releasing it there
        would let two drafts, or a draft and a cancel, interleave. Reads do not
        take it. Lock a sidecar separate from the state lock so a writer in
        another process can still answer reads between the mutation's saves.
        """
        with self._mutation_lock:
            if self._mutation_depth or self._path is None:
                yield
                return
            self._path.parent.mkdir(parents=True, exist_ok=True)
            lock_path = self._path.with_name(self._path.name + ".mutations.lock")
            with lock_path.open("a+b") as lock_file:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
                self._mutation_depth += 1
                try:
                    yield
                finally:
                    self._mutation_depth -= 1
                    fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)

    def _save(self) -> None:
        if self._path is None:
            return
        self._path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 1,
            "sessions": {
                key: value.model_dump(mode="json") for key, value in self._sessions.items()
            },
            "idempotency": [
                [sid, key, digest, result]
                for (sid, key), (digest, result) in self._idempotency.items()
            ],
        }
        fd, temporary = tempfile.mkstemp(dir=self._path.parent, prefix=".sessions-")
        try:
            with os.fdopen(fd, "w") as stream:
                json.dump(payload, stream)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, self._path)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)

    def list_sessions(self) -> list[ElicitationSession]:
        with self._state_access():
            return [session.model_copy(deep=True) for session in self._sessions.values()]

    @property
    def idempotency_size(self) -> int:
        with self._state_access():
            return len(self._idempotency)

    def get_idempotency(
        self, session_id: str, key: str, payload_hash: str
    ) -> dict[str, Any] | None:
        with self._state_access():
            record = self._idempotency.get((session_id, key))
            if record is None:
                return None
            stored_hash, result = record
            if stored_hash != payload_hash:
                raise ValueError(
                    "IDEMPOTENCY_CONFLICT: the key was already used with a different payload"
                )
            self._idempotency.move_to_end((session_id, key))
            return deepcopy(result)

    def record_idempotency(
        self,
        session_id: str,
        key: str,
        payload_hash: str,
        result: dict[str, Any],
    ) -> None:
        with self._state_access():
            existing = self._idempotency.get((session_id, key))
            if existing is not None and existing[0] != payload_hash:
                raise ValueError(
                    "IDEMPOTENCY_CONFLICT: the key was already used with a different payload"
                )
            self._idempotency[(session_id, key)] = (payload_hash, deepcopy(result))
            self._idempotency.move_to_end((session_id, key))
            while len(self._idempotency) > self._idempotency_limit:
                self._idempotency.popitem(last=False)
            self._save()

    def run_idempotent(
        self,
        session_id: str,
        key: str | None,
        payload_hash: str,
        mutation: Callable[[], dict[str, Any]],
    ) -> dict[str, Any]:
        """Serialize one mutation and cache a bounded replay-safe result."""
        with self._mutation_access():
            if key:
                cached = self.get_idempotency(session_id, key, payload_hash)
                if cached is not None:
                    return cached
            result = mutation()
            if key:
                self.record_idempotency(session_id, key, payload_hash, result)
            return deepcopy(result)

    def put(self, session: ElicitationSession) -> None:
        with self._state_access():
            self._sessions[session.session_id] = session.model_copy(deep=True)
            self._save()

    def get(self, session_id: str) -> ElicitationSession:
        with self._state_access():
            try:
                return self._sessions[session_id].model_copy(deep=True)
            except KeyError as exc:
                raise NotFoundError(
                    f"ELICITATION_SESSION_EXPIRED: no session '{session_id}' "
                    "(session not found in this workspace)"
                ) from exc

    def update(self, session_id: str, mutator: Any) -> ElicitationSession:
        """Mutate inside the lock; returns a deep copy."""
        with self._state_access():
            session = self._sessions.get(session_id)
            if session is None:
                raise NotFoundError(
                    f"ELICITATION_SESSION_EXPIRED: no session '{session_id}' "
                    "(session not found in this workspace)"
                )
            mutator(session)
            session.updated_at = datetime.now(UTC).isoformat()
            self._sessions[session_id] = session
            self._save()
            return session.model_copy(deep=True)

    def delete(self, session_id: str) -> None:
        with self._state_access():
            self._sessions.pop(session_id, None)
            self._idempotency = OrderedDict(
                (key, value) for key, value in self._idempotency.items() if key[0] != session_id
            )
            self._save()

    def set_answer_metadata(
        self, session_id: str, turn_id: int, provider: str | None, model: str | None
    ) -> None:
        def _mutate(session: ElicitationSession) -> None:
            for turn in session.turns:
                if turn.id == turn_id:
                    turn.provider = provider
                    turn.model = model

        self.update(session_id, _mutate)

    def put_turn_evaluation(self, session_id: str, turn_id: int, evaluation: Any) -> None:
        payload = (
            evaluation.model_dump(mode="json") if hasattr(evaluation, "model_dump") else evaluation
        )

        def _mutate(session: ElicitationSession) -> None:
            for turn in session.turns:
                if turn.id == turn_id:
                    turn.evaluation = payload

        self.update(session_id, _mutate)

    def rename_to_completed(self, session_id: str) -> ElicitationSession:
        def _mutate(session: ElicitationSession) -> None:
            session.status = "completed"
            session.stages[session.current_stage].status = "approved"

        return self.update(session_id, _mutate)

    def put_base_version(self, session_id: str, version: int) -> None:
        def _mutate(session: ElicitationSession) -> None:
            session.base_specification_version = int(version)

        self.update(session_id, _mutate)

    def append_asked_question(self, session_id: str, stage_id: str, question: str) -> None:
        def _mutate(session: ElicitationSession) -> None:
            progress = session.stages.get(stage_id)
            if progress is not None and question not in progress.asked_questions:
                progress.asked_questions.append(question)

        self.update(session_id, _mutate)

    def put_invalidations(self, session_id: str, invalidations: list[dict[str, Any]]) -> None:
        def _mutate(session: ElicitationSession) -> None:
            session.invalidations = list(invalidations)

        self.update(session_id, _mutate)

    def mark_stages_needs_review(self, session_id: str, entries: list[tuple[str, str]]) -> None:
        def _mutate(session: ElicitationSession) -> None:
            for stage_id, _reason in entries:
                progress = session.stages.get(stage_id)
                if progress is None or progress.status in {"not_started", "needs_review"}:
                    continue
                progress.status = "needs_review"

        self.update(session_id, _mutate)

    def mark_stage_needs_review(self, session_id: str, stage_id: str, reason: str) -> None:
        def _mutate(session: ElicitationSession) -> None:
            progress = session.stages.get(stage_id)
            if progress is not None and progress.status == "approved":
                progress.status = "needs_review"

        self.update(session_id, _mutate)

    def put_pending_preview(self, session_id: str, preview: dict[str, Any] | None) -> None:
        def _mutate(session: ElicitationSession) -> None:
            session.pending_preview = preview

        self.update(session_id, _mutate)

    def put_pending_preview_if(
        self, session_id: str, preview: dict[str, Any], expected: Mapping[str, Any]
    ) -> None:
        """Write the preview only if the session still matches `expected`, atomically."""

        def _mutate(session: ElicitationSession) -> None:
            if any(getattr(session, name) != value for name, value in expected.items()):
                raise ValueError(
                    "ELICITATION_STATE_CONFLICT: the session changed while the preview "
                    "was being prepared; preview again"
                )
            session.pending_preview = preview

        self.update(session_id, _mutate)

    def put_pending_patch(self, session_id: str, patch: dict[str, Any] | None) -> None:
        def _mutate(session: ElicitationSession) -> None:
            session.pending_patch = patch
            # The proposer belongs to the patch: every path that sets or clears
            # the pending patch clears it in the same save.
            session.pending_proposed_by = None

        self.update(session_id, _mutate)

    def record_deferred_questions(
        self, session_id: str, stage_id: str, questions: list[str]
    ) -> None:
        def _mutate(session: ElicitationSession) -> None:
            progress = session.stages.get(stage_id)
            if progress is None:
                return
            for question in questions:
                if question not in progress.deferred_questions:
                    progress.deferred_questions.append(question)

        self.update(session_id, _mutate)

    def put_assistant_attempts(self, session_id: str, attempts: list[dict[str, Any]]) -> None:
        def _mutate(session: ElicitationSession) -> None:
            session.last_assistant_attempts = [dict(item) for item in attempts]

        self.update(session_id, _mutate)


_SESSION_STATUSES = frozenset(
    {
        "active",
        "awaiting_answer",
        "awaiting_approval",
        "revision_requested",
        "completed",
        "cancelled",
    }
)
_STAGE_STATUSES = frozenset(
    {
        "not_started",
        "clarifying",
        "limit_reached",
        "draft_ready",
        "awaiting_approval",
        "approved",
        "needs_review",
        "cancelled",
    }
)


class ElicitationEngine:
    """Owns the session state machine; contains no study-specific questions."""

    def __init__(self, registry: WorkflowRegistry, store: ElicitationSessionStore) -> None:
        self.registry = registry
        self.store = store

    def start_session(
        self,
        *,
        specification_id: str,
        workflow_id: str,
        model_profile_id: str,
        researcher_id: str,
        base_specification_version: int = 1,
        session_id: str | None = None,
        mode: str = "guided",
        agent_id: str | None = None,
    ) -> ElicitationSession:
        if session_id:
            try:
                existing = self.store.get(session_id)
            except KeyError:
                existing = None
            if existing is not None:
                # Reusing a session id must not silently route the conversation to
                # a different study or workflow than the caller asked for (M16).
                if (
                    existing.specification_id != specification_id
                    or existing.workflow_id != workflow_id
                ):
                    raise ValueError(
                        f"ELICITATION_SESSION_CONFLICT: session '{session_id}' belongs to "
                        f"specification '{existing.specification_id}' (workflow "
                        f"'{existing.workflow_id}'), not '{specification_id}' ({workflow_id})"
                    )
                # An existing session keeps the definition it recorded, so a
                # reissued start is a read of that definition, not of the latest.
                self.registry.get(existing.workflow_id, existing.workflow_version)
                return existing
        workflow = self.registry.get(workflow_id)
        if not workflow.stages:
            raise ValueError(f"WORKFLOW_INVALID: workflow '{workflow_id}' has no stages")
        first = workflow.stages[0]
        session = ElicitationSession(
            session_id=str(session_id or uuid.uuid4()),
            specification_id=specification_id,
            workflow_id=workflow_id,
            workflow_version=workflow.version,
            model_profile_id=model_profile_id,
            researcher_id=researcher_id,
            mode=cast(Any, mode),
            agent_id=agent_id,
            current_stage=first.id,
            current_question=first.opening_question,
            base_specification_version=int(base_specification_version),
            stages={
                stage.id: StageProgress(
                    id=stage.id,
                    decision_coverage={
                        decision.id: "unresolved" for decision in stage.critical_decisions
                    },
                )
                for stage in workflow.stages
            },
        )
        session.stages[first.id].status = "clarifying"
        self.store.put(session)
        return session

    def require_session(self, session_id: str) -> ElicitationSession:
        return self.store.get(session_id)

    def workflow_for(self, session: ElicitationSession) -> WorkflowDefinition:
        """The definition exactly as the session recorded it.

        Every action on an existing session goes through this, so a version the
        registry no longer holds is refused here, before any cache lookup or
        write, instead of being served by whatever version is latest.
        """
        return self.registry.get(session.workflow_id, session.workflow_version)

    def stage_for(self, session: ElicitationSession) -> tuple[WorkflowDefinition, Any]:
        workflow = self.workflow_for(session)
        return workflow, workflow.stage(session.current_stage)

    def record_researcher_answer(
        self,
        session: ElicitationSession,
        *,
        answer: str,
        response_mode: Literal["suggested", "edited", "free_form"] = "free_form",
        question: str | None = None,
        suggestions: tuple[tuple[str, str], ...] = (),
    ) -> ElicitationTurn:
        turn = ElicitationTurn(
            id=len(session.turns) + 1,
            stage_id=session.current_stage,
            question=question or session.current_question,
            suggestions=tuple(suggestions),
            answer=answer,
            response_mode=response_mode,
        )
        session.turns = [*session.turns, turn]
        if not session.stages[session.current_stage].review_mode:
            session.stages[session.current_stage].turn_count += 1
        self.store.update(
            session.session_id,
            lambda stored: stored.__dict__.update(session.model_copy(deep=True).__dict__),
        )
        return turn

    def record_agent_statement(
        self,
        session_id: str,
        *,
        answer: str,
        recorded_by: str,
        question: str | None = None,
    ) -> ElicitationTurn:
        """Append a statement the agent recorded, as a turn, without a model call.

        The turn carries its recorder and the current stage and question. It
        is the only thing this writes: unlike an assistant-evaluated answer it
        leaves the stage's turn count and decision coverage untouched, so the
        agent's statement does not advance the guided clarification loop.
        """
        turn: ElicitationTurn | None = None

        def _mutate(stored: ElicitationSession) -> None:
            nonlocal turn
            turn = ElicitationTurn(
                id=len(stored.turns) + 1,
                stage_id=stored.current_stage,
                question=stored.current_question if question is None else question,
                answer=answer,
                response_mode="free_form",
                recorded_by=recorded_by,
            )
            stored.turns = [*stored.turns, turn]

        self.store.update(session_id, _mutate)
        assert turn is not None
        return turn

    def transition(
        self,
        session: ElicitationSession,
        session_status: str,
        *,
        stage_status: str | None = None,
        question: str | None = None,
        suggestions: tuple[tuple[str, str], ...] | None = None,
    ) -> None:
        if session_status not in _SESSION_STATUSES:
            raise ValueError(f"ELICITATION_STATE_CONFLICT: unknown status '{session_status}'")
        if stage_status is not None and stage_status not in _STAGE_STATUSES:
            raise ValueError(f"ELICITATION_STATE_CONFLICT: unknown stage status '{stage_status}'")
        if session_status == "completed":
            raise ValueError(
                "ELICITATION_STATE_CONFLICT: completed is set only by final stage approval"
            )
        if session.status in {"cancelled", "completed"} and session_status != session.status:
            raise ValueError(
                f"ELICITATION_STATE_CONFLICT: cannot move session from "
                f"{session.status} to {session_status}"
            )
        allowed = {
            ("awaiting_answer", "awaiting_answer"),
            ("awaiting_answer", "awaiting_approval"),
            ("awaiting_approval", "revision_requested"),
            ("awaiting_approval", "awaiting_answer"),
            ("awaiting_approval", "awaiting_approval"),
            ("awaiting_answer", "awaiting_approval"),
            ("revision_requested", "awaiting_answer"),
            ("revision_requested", "awaiting_approval"),
            ("active", "awaiting_answer"),
        }
        if (session.status, session_status) not in allowed and session_status not in {"cancelled"}:
            raise ValueError(
                f"ELICITATION_STATE_CONFLICT: cannot move session from "
                f"{session.status} to {session_status}"
            )
        session.status = cast(Any, session_status)
        if stage_status is not None:
            session.stages[session.current_stage].status = cast(Any, stage_status)
        if question is not None:
            session.current_question = question
        if suggestions is not None:
            session.current_suggestions = suggestions
        self.store.update(
            session.session_id,
            lambda stored: stored.__dict__.update(session.model_copy(deep=True).__dict__),
        )

    def cancel(self, session_id: str) -> ElicitationSession:
        def _mutate(session: ElicitationSession) -> None:
            session.status = "cancelled"
            for progress in session.stages.values():
                if progress.status not in {"approved"}:
                    progress.status = "cancelled"

        return self.store.update(session_id, _mutate)

    def mark_approved(
        self, session: ElicitationSession, *, revision: int, summary: str | None = None
    ) -> None:
        def _mutate(stored: ElicitationSession) -> None:
            progress = stored.stages[stored.current_stage]
            progress.status = "approved"
            progress.accepted_revision = int(revision)
            if summary:
                progress.accepted_summary = summary

        self.store.update(session.session_id, _mutate)
