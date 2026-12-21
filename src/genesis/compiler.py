"""Deterministic compilation of a canonical GENESIS study package."""

from __future__ import annotations

import ast
import hashlib
import json
import math
import os
import re
import shutil
import stat
import tempfile
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml  # type: ignore[import-untyped]
from pydantic import ValidationError

from .execution_manifest import _exclusion_reason, build_package_closure, symlink_refusal
from .information_timing import (
    KEYED_APPEND_VALUE_TYPES,
    MODEL_EFFECT_VALUE_TYPES,
    _predicate_paths,
    declared_ops,
    model_effect_problems,
    timing_diagnostics,
)
from .measurement import measurement_diagnostics
from .providers import split_prompt_roles
from .runtime import (
    STATE_VALUE_TYPES,
    _actor_record_entry,
    _actor_record_ids,
    _actor_record_values,
    _ActorRecordError,
    _cap_rule,
    _is_round_bound,
    _project_rule,
    _resolve_path,
    context_availability_rule,
    edge_delays,
    expand_protocol_conditions,
)
from .schema_validation import PackageSchemaCatalog, SchemaValidationError
from .specification.models import (
    STABLE_ID_PATTERN,
    SUPPORTED_MODEL_PROVIDERS,
    ActorSelector,
    DomainSpec,
    ModelsSpec,
    OpennessSpec,
    OutcomesSpec,
    ProtocolSpec,
    StrictModel,
    StudySpec,
    TheorySpec,
)
from .theory_execution import compile_theory_execution

# Keys a canonical artifact used to accept and no longer does. Strict models
# reject an unknown key with a pydantic error that says only "extra inputs are
# not permitted" -- true, but useless to a researcher whose package was valid
# last month. A retired key gets a sentence saying where the thing went instead.
#
# These are refused, not dropped: silently ignoring a declared `replications: 3`
# would quietly change how much of the study runs.
RETIRED_KEYS: dict[str, dict[str, str]] = {
    "protocol": {
        "replications": (
            "how many draws to take is chosen when the study is run, not when it "
            "is specified; remove it here and pass replications to the run"
        ),
        "budgets": (
            "an event cap guards against runaway spend rather than describing the "
            "design; remove it here and pass max_events to the run"
        ),
        "checkpoints": (
            "nothing has ever read this: the runtime takes no checkpoints from a "
            "protocol declaration, so it promised a durability policy that does "
            "not exist; remove it"
        ),
        "replay_retention": (
            "nothing has ever read this: replay keeps what the run recorded, and "
            "no retention policy is applied from here; remove it"
        ),
    },
}

# Keys that were accepted and changed nothing. The model no longer has them, so a
# package declaring one is refused with PROTOCOL_KEY_UNREAD instead of compiling.
UNREAD_KEYS: dict[str, dict[str, str]] = {
    "protocol": {
        "phases": (
            "nothing reads named phases: they gated nothing; to act in particular "
            "rounds use a process trigger {type: condition, predicate: {path: "
            "protocol.phase, ...}}; `genesis drop-unread` removes it"
        ),
        "model_freezing": (
            "nothing reads it: models are pinned by the build and by the model "
            "profile versions in models.yaml; remove it (`genesis drop-unread`)"
        ),
    },
}
# What the declaration was meant to do lives on the process.
THEORY_DELAY_ROUNDS_MESSAGE = (
    "nothing reads a theory delay's `rounds`; the delay the scheduler honours is "
    "`dependencies.delay.rounds` on the process, so declare it there and remove it here "
    "(`genesis drop-unread`)"
)

# What the service wrote for these keys before they were refused: model defaults the
# researcher never declared. A stored specification carrying exactly these declares nothing.
LEGACY_DEFAULTS: dict[str, Any] = {"phases": [], "model_freezing": True}


def drop_legacy_defaults(name: str, document: Mapping[str, Any]) -> dict[str, Any]:
    """Remove the old service's default values of the unread keys; any other value stays."""
    kept = dict(document)
    if name == "protocol":
        for key, default in LEGACY_DEFAULTS.items():
            # `is` keeps 1 from standing in for True.
            if key in kept and kept[key] == default and type(kept[key]) is type(default):
                del kept[key]
    delays = kept.get("delays")
    if name == "theory" and isinstance(delays, list):
        kept["delays"] = [
            {k: v for k, v in d.items() if not (k == "rounds" and v == 0 and v is not False)}
            if isinstance(d, Mapping)
            else d
            for d in delays
        ]
    return kept


# The only keys of a protocol's `matching` the engine reads.
MATCHING_KEYS = frozenset({"enabled", "shared_streams"})


def drop_unread(
    name: str, document: Mapping[str, Any]
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """``document`` without the keys the compiler refuses, and what went (legacy defaults aside)."""
    kept = drop_legacy_defaults(name, document)
    removed: list[dict[str, Any]] = []
    for key in UNREAD_KEYS.get(name, {}):
        if key in kept:
            removed.append({"path": f"/{name}/{key}", "value": kept.pop(key)})
    delays = kept.get("delays")
    if name == "theory" and isinstance(delays, list):
        for index, delay in enumerate(delays):
            if isinstance(delay, Mapping) and "rounds" in delay:
                delays[index] = {k: v for k, v in delay.items() if k != "rounds"}
                removed.append({"path": f"/theory/delays/{index}/rounds", "value": delay["rounds"]})
    matching = kept.get("matching")
    if name == "protocol" and isinstance(matching, Mapping):
        kept["matching"] = {k: v for k, v in matching.items() if k in MATCHING_KEYS}
        for key in sorted(matching.keys() - MATCHING_KEYS):
            removed.append({"path": f"/protocol/matching/{key}", "value": matching[key]})
    return kept, removed


def carry_unread(name: str, on_disk: Mapping[str, Any], written: dict[str, Any]) -> dict[str, Any]:
    """``written`` plus the unread keys ``on_disk`` declares, so a save keeps what load strips.

    The legacy defaults stay dropped. A theory delay that declares ``rounds`` is carried
    whole when the saved form no longer lists that process, so the refusal still names it.
    """
    on_disk = drop_legacy_defaults(name, on_disk)
    for key in UNREAD_KEYS.get(name, {}):
        if key in on_disk:
            written[key] = on_disk[key]
    old = on_disk.get("delays")
    if name == "theory" and isinstance(old, list):
        delays = written["delays"] = list(written.get("delays") or [])
        for delay in old:
            if not (isinstance(delay, Mapping) and "rounds" in delay):
                continue
            for index, kept in enumerate(delays):
                if isinstance(kept, dict) and kept.get("process") == delay.get("process"):
                    delays[index] = {**kept, "rounds": delay["rounds"]}
                    break
            else:
                delays.append(dict(delay))
    return written


CANONICAL: dict[str, type[StrictModel]] = {
    "study": StudySpec,
    "openness": OpennessSpec,
    "theory": TheorySpec,
    "domain": DomainSpec,
    "protocol": ProtocolSpec,
    "outcomes": OutcomesSpec,
    "models": ModelsSpec,
}


def _source_file_for(path: str) -> str:
    """The canonical file a diagnostic path belongs to.

    Compiler paths come in both spellings ('/protocol' and
    'openness.processes.x'); both name their section first.
    """
    first = str(path).lstrip("/").replace(".", "/").split("/", 1)[0]
    return f"{first}.yaml" if first in CANONICAL else "package"


@dataclass(frozen=True)
class ValidationRecord:
    code: str
    severity: str
    source_file: str
    json_pointer: str
    related_ids: tuple[str, ...]
    message: str
    remediation: str


class ValidationIssue(ValueError):
    def __init__(
        self,
        issues: list[ValidationRecord],
        dependency_sections: tuple[str | None, ...] | None = None,
    ):
        self.issues = issues
        # Kept beside the records so a wholesale ``record.__dict__`` serialiser
        # (the /compile error body) still sees the record's base fields only.
        self.dependency_sections = (
            dependency_sections if dependency_sections is not None else tuple(None for _ in issues)
        )
        # A message that already names its code (the actor-source check needs
        # that so an approval refusal carries it) should not print it twice.
        super().__init__(
            "\n".join(
                item.message
                if item.message.startswith(f"{item.code}: ")
                else f"{item.code}: {item.message}"
                for item in issues
            )
        )


def _exact_file(path: Path) -> bool:
    """Whether ``path`` is a file whose name matches in case, even on a case-folding disk."""
    return path.is_file() and path.name in {entry.name for entry in path.parent.iterdir()}


def _state_spellings(path: str) -> tuple[str, ...]:
    """The two ways a state path is written: bare, or under the ``state`` root."""
    return (path, path[6:] if path.startswith("state.") else f"state.{path}")


def _resolve_context_policies(domain: DomainSpec) -> list[dict[str, Any]]:
    """Merge ``domain.availability`` temporal conditions into context policies.

    The context engine reads ``available_when`` from policy definitions.
    """
    availability_map: dict[str, Any] = {}
    for entry in domain.availability:
        entry_dict = entry if isinstance(entry, dict) else entry.model_dump(mode="json")
        path = entry_dict.get("path")
        when = entry_dict.get("available_when")
        if path and isinstance(when, dict):
            availability_map[str(path)] = when
    policies = []
    for policy in domain.visibility:
        if hasattr(policy, "model_dump"):
            merged = dict(policy.model_dump(mode="json"))
        elif isinstance(policy, dict):
            merged = dict(policy)
        else:
            continue
        if availability_map:
            existing = merged.get("available_when")
            if not isinstance(existing, dict):
                existing = {}
            allowed = {str(item) for item in merged.get("allow") or ()}
            # `state.board` and `board` read the same state; key the rule as the policy allows it.
            rules = {
                next((s for s in _state_spellings(path) if s in allowed), path): when
                for path, when in availability_map.items()
            }
            merged["available_when"] = {**rules, **existing}
        policies.append(merged)
    return policies


def _validate_availability_rules(domain: DomainSpec) -> list[dict[str, str]]:
    """Refuse an availability rule the runtime would silently ignore.

    A rule the runtime does not recognise skips every check and leaves the item
    available always -- which is how gates written as bare predicates went open
    unnoticed. A key must be a rule key, a predicate key, or an allowed path
    carrying its own rule; anything else is a typo that reads as a gate.
    """
    from .runtime import AVAILABILITY_KEYS, PREDICATE_KEYS

    known = AVAILABILITY_KEYS | PREDICATE_KEYS
    errors: list[dict[str, str]] = []
    allowed_anywhere = {
        str(path)
        for policy in domain.visibility
        for path in (policy if isinstance(policy, dict) else policy.model_dump(mode="json")).get(
            "allow"
        )
        or ()
    }
    for index, entry in enumerate(domain.availability):
        entry_dict = entry if isinstance(entry, dict) else entry.model_dump(mode="json")
        path = str(entry_dict.get("path"))
        if not allowed_anywhere.intersection(_state_spellings(path)):
            errors.append(
                {
                    "code": "AVAILABILITY_RULE_INERT",
                    "severity": "error",
                    "path": f"domain.availability.{index}",
                    "message": (
                        f"availability rule for '{path}' names a path no context policy "
                        "allows, so it gates nothing"
                    ),
                }
            )
    for policy in domain.visibility:
        definition = policy if isinstance(policy, dict) else policy.model_dump(mode="json")
        when = definition.get("available_when") or {}
        if not isinstance(when, Mapping):
            continue
        allowed = {str(path) for path in definition.get("allow") or ()}
        for key, rule in when.items():
            where = f"domain.visibility.{definition.get('id')}.available_when.{key}"
            if key in known:
                continue
            if key not in allowed or not isinstance(rule, Mapping):
                errors.append(
                    {
                        "code": "AVAILABILITY_RULE_INERT",
                        "severity": "error",
                        "path": where,
                        "message": (
                            f"'{key}' is neither an availability key ({', '.join(sorted(known))}) "
                            "nor a path this policy allows; the runtime would ignore it and "
                            "leave the item available always"
                        ),
                    }
                )
                continue
            stray = sorted(set(rule) - known)
            if stray:
                errors.append(
                    {
                        "code": "AVAILABILITY_RULE_INERT",
                        "severity": "error",
                        "path": where,
                        "message": (
                            f"the rule for '{key}' has keys the runtime does not read: "
                            f"{', '.join(stray)}; they would be ignored and the item left "
                            "available always"
                        ),
                    }
                )
    return errors


def _validate_context_allow(domain: DomainSpec) -> list[dict[str, str]]:
    """Refuse a context allow entry that resolves to nothing.

    The context engine reads an entry from one of its namespaces, or else as a
    state id, and silently skips a path that is not there. So an entry naming an
    artifact type, an attribute, or the protocol reads as a grant but delivers
    nothing: the clickbait detector's policy allowed only `article`, and every
    detector call was sent an empty context while scoring articles it never saw.
    """
    from .runtime import CONTEXT_ROOTS

    states = {state.id for state in domain.states}
    artifacts = {artifact.id for artifact in domain.artifacts}
    attributes = {attribute.id for attribute in domain.attributes}
    errors: list[dict[str, str]] = []
    for policy in domain.visibility:
        definition = policy if isinstance(policy, dict) else policy.model_dump(mode="json")
        for entry in definition.get("allow") or ():
            parts = str(entry).split(".")
            head = parts[0]
            if head in CONTEXT_ROOTS and (head != "state" or len(parts) == 1 or parts[1] in states):
                continue
            if head in states:
                continue
            if head == "state":
                why = f"'{parts[1]}' is not a declared state"
                hint = f"declared states: {', '.join(sorted(states)) or 'none'}"
            elif head in artifacts:
                why = f"'{head}' is an artifact type, not a state"
                hint = "artifacts a process consumes reach its model through `inputs`"
            elif head == "protocol":
                why = "the protocol is not part of a model's context"
                hint = (
                    "the round reaches a prompt through {phase}; `protocol.phase` is read "
                    "only by availability predicates"
                )
            elif head in attributes or head == "attributes":
                why = f"'{head}' is an attribute, not a state"
                hint = "actor attributes are not delivered through context; carry them in a state"
            else:
                why = f"'{head}' is neither a context namespace nor a declared state"
                hint = f"namespaces: {', '.join(CONTEXT_ROOTS)}"
            errors.append(
                {
                    "code": "CONTEXT_ALLOW_UNRESOLVED",
                    "severity": "error",
                    "path": f"domain.visibility.{definition.get('id')}.allow",
                    "message": (
                        f"allow entry '{entry}' resolves to nothing: {why}, so the policy "
                        f"delivers nothing for it; {hint}"
                    ),
                }
            )
    return errors


def _validate_prompt_context(
    source: Path, openness: OpennessSpec, domain: DomainSpec
) -> list[dict[str, str]]:
    """Refuse a model prompt that never puts its authorised context in front of it.

    The request a model receives is the rendered prompt and nothing else, and
    context enters it only through `{context}` or `{context.<path>}`. A prompt
    without either sends none of what the process's context policy allows, so
    the policy -- and every condition gate on it -- is inert for that model.
    Every clickbait prompt was a prompt specification saved as a dict repr, and
    each model answered blind. A process whose policy allows nothing -- the
    built-in private, public and none allow nothing -- may omit it.
    """
    from .information_timing import MODEL_CALL_MODES
    from .providers import _PLACEHOLDER

    allows = {
        str(policy.get("id")): [str(item) for item in policy.get("allow") or ()]
        for policy in _resolve_context_policies(domain)
    }
    grants = {policy_id: bool(allow) for policy_id, allow in allows.items()}
    errors: list[dict[str, str]] = []
    for process in openness.processes:
        if process.executor.mode not in MODEL_CALL_MODES or not process.prompt_ref:
            continue
        path = source / "prompts" / f"{process.prompt_ref}.txt"
        if not path.is_file():
            continue  # a missing template renders as the whole context
        matches = list(_PLACEHOLDER.finditer(path.read_text()))
        heads = {item.split(".")[0] for item in allows.get(str(process.context_policy), [])}
        for match in matches:
            # ContextEngine.build delivers every namespace, inputs included, only
            # when the policy allows it, so none is exempt.
            if match.group(1) and match.group(1).split(".")[0] not in heads:
                errors.append(
                    {
                        "code": "PROMPT_CONTEXT_PATH_UNKNOWN",
                        "severity": "error",
                        "path": f"prompts/{path.name}",
                        "message": (
                            f"process '{process.id}' prompt '{process.prompt_ref}' uses "
                            f"{match.group(0)}, but policy '{process.context_policy}' "
                            f"allows no '{match.group(1).split('.')[0]}' path "
                            f"(allowed: {', '.join(sorted(heads)) or 'nothing'}), so it "
                            "would render as null"
                        ),
                    }
                )
        if not grants.get(str(process.context_policy or "none"), False):
            continue
        placeholders = {match.group(0) for match in matches}
        if any(item == "{context}" or item.startswith("{context.") for item in placeholders):
            continue
        errors.append(
            {
                "code": "PROMPT_OMITS_CONTEXT",
                "severity": "error",
                "path": f"prompts/{path.name}",
                "message": (
                    f"process '{process.id}' is granted context by '{process.context_policy}', "
                    f"but its prompt '{process.prompt_ref}' contains neither {{context}} nor "
                    "{context.<path>}, so the model is sent none of it; a prompt is plain text, "
                    "and context reaches the model only through those placeholders"
                ),
            }
        )
    return errors


def _validate_context_scope(domain: DomainSpec) -> list[dict[str, str]]:
    """Reject malformed scopes and caps before a run can depend on them (CTX-008).

    Every entry carries a code. The compiler builds its validation records by
    code, and an entry without one crashed it with a KeyError instead of being
    reported -- so no malformed declaration was ever actually refused.

    A scope's ``in`` may hold an ``actor_record`` entry, which the runtime
    resolves from a population state (CTX-002). The entry's shape is checked by
    the runtime's own function, so compile and run accept the same entries and
    refuse the others as ``CONTEXT_SCOPE_INVALID`` with the runtime's reason.
    The population it names is then checked as far as compile can: an
    undeclared state is ``CONTEXT_SCOPE_STATE_UNKNOWN``; a path into the
    empirical envelope that is not its ``rows`` is ``CONTEXT_SCOPE_INVALID``;
    an inline ``initial`` that cannot be a record list is refused with
    ``CONTEXT_SCOPE_INVALID``, ``CONTEXT_SCOPE_FIELD_UNKNOWN`` or
    ``CONTEXT_SCOPE_LIST_UNKNOWN``. A population a process or a file supplies
    is checked when context is assembled, not here.
    """
    errors: list[dict[str, str]] = []
    states = {str(state.id): state for state in domain.states}
    state_ids = set(states)
    state_initials = {state_id: state.initial for state_id, state in states.items()}
    empirical = str(getattr(domain.initialization, "mode", "") or "") == "empirical"
    seeded = str(getattr(domain.initialization, "state_field", "") or "") if empirical else ""

    def fail(code: str, path: str, message: str) -> None:
        errors.append({"code": code, "severity": "error", "path": path, "message": message})

    for policy in domain.visibility:
        raw = policy.model_dump(mode="json") if hasattr(policy, "model_dump") else policy
        if not isinstance(raw, dict):
            continue
        policy_id = str(raw.get("id", ""))
        allowed = {str(item) for item in (raw.get("allow") or ())}
        # A malformed cap otherwise fails during a run rather than at
        # compilation, which is where every other declaration is checked.
        cardinality = raw.get("cardinality") or {}
        if isinstance(cardinality, dict):
            for path, cap in cardinality.items():
                try:
                    _cap_rule(cap)
                except ValueError as exc:
                    fail(
                        "CONTEXT_CARDINALITY_INVALID",
                        f"domain.visibility.{policy_id}.cardinality.{path}",
                        str(exc),
                    )
        project = raw.get("project") or {}
        if not isinstance(project, dict):
            fail(
                "CONTEXT_PROJECT_INVALID",
                f"domain.visibility.{policy_id}.project",
                "project must be a mapping",
            )
            project = {}
        for path, rule in project.items():
            where = f"domain.visibility.{policy_id}.project.{path}"
            if str(path) not in allowed:
                fail(
                    "CONTEXT_PROJECT_INVALID",
                    where,
                    f"project names '{path}', which the policy does not allow",
                )
            try:
                _project_rule(rule)
            except ValueError as exc:
                fail("CONTEXT_PROJECT_INVALID", where, str(exc))
        scope = raw.get("scope") or {}
        if not isinstance(scope, dict):
            fail(
                "CONTEXT_SCOPE_INVALID",
                f"domain.visibility.{policy_id}.scope",
                "scope must be a mapping",
            )
            continue
        for path, rule in scope.items():
            where = f"domain.visibility.{policy_id}.scope.{path}"
            if str(path) not in allowed:
                fail(
                    "CONTEXT_SCOPE_INVALID",
                    where,
                    f"scope names '{path}', which the policy does not allow",
                )
            if not isinstance(rule, dict):
                fail("CONTEXT_SCOPE_INVALID", where, "scope rule must be a mapping")
                continue
            unknown = set(rule) - {"field", "in"}
            if unknown:
                fail(
                    "CONTEXT_SCOPE_INVALID",
                    where,
                    f"scope rule has unknown keys: {', '.join(sorted(unknown))}",
                )
            field = rule.get("field")
            if not isinstance(field, str) or not field:
                fail("CONTEXT_SCOPE_INVALID", where, "scope rule requires a non-empty 'field'")
            else:
                try:
                    _resolve_path({}, field)
                except ValueError as exc:
                    fail("CONTEXT_SCOPE_INVALID", where, f"scope field '{field}': {exc}")
            selectors = rule.get("in")
            if selectors is None:
                fail("CONTEXT_SCOPE_INVALID", where, "scope rule requires 'in'")
                continue
            if isinstance(selectors, str):
                selectors = [selectors]
            elif isinstance(selectors, Mapping):
                selectors = [selectors]
            if not isinstance(selectors, list | tuple) or not selectors:
                fail(
                    "CONTEXT_SCOPE_INVALID",
                    where,
                    "'in' must be a selector path or a non-empty list",
                )
                continue
            for selector in selectors:
                if isinstance(selector, Mapping):
                    for code, reason in _actor_record_scope_errors(
                        selector, state_initials, seeded
                    ):
                        fail(code, where, reason)
                    continue
                problem = _selector_problem(selector, state_ids)
                if problem:
                    fail("CONTEXT_SCOPE_INVALID", where, problem)
    return errors


def _policy_allows(domain: DomainSpec) -> list[tuple[str, str]]:
    """Every (policy id, allowed path) a domain declares."""
    found: list[tuple[str, str]] = []
    for policy in domain.visibility:
        raw = policy.model_dump(mode="json") if hasattr(policy, "model_dump") else policy
        if not isinstance(raw, dict):
            continue
        found.extend((str(raw.get("id", "")), str(path)) for path in raw.get("allow") or ())
    return found


def _retry_fallback_outputs(process: Any) -> Any:
    """The outputs a retry policy substitutes when every attempt fails."""
    policy = getattr(process, "retry_policy", None)
    if isinstance(policy, Mapping):
        return policy.get("fallback_outputs")
    return getattr(policy, "fallback_outputs", None)


def _validate_input_producers(
    domain: DomainSpec, openness: OpennessSpec, warnings: list[dict[str, Any]] | None = None
) -> list[dict[str, str]]:
    """Refuse an input artifact no process produces.

    An artifact exists only because some process outputs it, so an input naming
    one nothing produces reads empty in every round of every condition. The
    process still runs, the actor still answers, and the study still reports --
    on an actor that was never shown the thing the design says it acts on. A
    creator reading a prior-performance artifact nobody writes publishes forty
    times with no feedback at all, which is not a finding about the phenomenon.
    """
    # ``outputs`` is the ordinary channel, not the only one: the runtime also
    # produces from a recorded_artifact executor's declared outputs and from a
    # retry policy's fallback outputs. Counting only the first refused packages
    # whose producer used another -- and with the check disabled they compiled,
    # ran and delivered the artifact. This refusal blocks a package outright, so
    # missing a channel costs far more than accepting one it cannot interpret.
    produced: set[str] = set()
    for process in openness.processes:
        produced.update(
            str(output.artifact_type) for output in process.outputs or () if output.artifact_type
        )
        parameters = getattr(process.executor, "parameters", None) or {}
        for channel in (parameters.get("outputs"), _retry_fallback_outputs(process)):
            if isinstance(channel, Mapping | list | tuple):
                produced.update(str(name) for name in channel)
    # An input names an artifact *id*; an output declares an artifact *type*, and
    # the two are often but not always the same string.
    declared = {
        str(artifact.id): str(artifact.artifact_type or artifact.id)
        for artifact in domain.artifacts
    }
    errors: list[dict[str, str]] = []
    warnings = [] if warnings is None else warnings
    for process in openness.processes:
        for name in process.inputs or ():
            artifact = str(name)
            # A reference to an undeclared artifact is already refused elsewhere;
            # this is the declared-but-unproduced case.
            if artifact not in declared:
                continue
            if artifact in produced:
                continue
            if declared[artifact] in produced:
                # Tolerated, because a channel this check cannot read might key
                # its output by the id. But the ordinary path keys inputs by the
                # artifact's own id, so a consumer naming an id whose only
                # producer declares the *type* receives nothing: probed, the
                # matching-id case delivers one input and this case delivers
                # none. Advisory rather than refused, because the whole point of
                # the tolerance is that this check cannot see every producer.
                warnings.append(
                    {
                        "code": "INPUT_ARTIFACT_TYPE_ONLY",
                        "severity": "warning",
                        "dependency_section": "openness",
                        "path": f"openness.processes.{process.id}.inputs/{artifact}",
                        "message": (
                            f"process '{process.id}' reads artifact '{artifact}', which nothing "
                            f"produces under that id; only its type "
                            f"'{declared[artifact]}' is produced. Unless a producer keys its "
                            "output by the id, this input is empty in every round"
                        ),
                    }
                )
                continue
            errors.append(
                {
                    "code": "INPUT_ARTIFACT_UNPRODUCED",
                    "severity": "error",
                    "dependency_section": "openness",
                    "path": f"openness.processes.{process.id}.inputs/{artifact}",
                    "message": (
                        f"process '{process.id}' reads artifact '{artifact}', which no "
                        "process produces; it would be empty in every round"
                    ),
                }
            )
    return errors


def _update_type_problem(
    index: int, state_id: str, op: str, value_type: str, process: Any
) -> str | None:
    """Why an update's op cannot apply to its state's declared ``value_type``.

    The table is the one ``STATE_EFFECT_INVALID`` reads. An op the table does
    not list (``set``, ``remove``, a custom op) fits any type. An ``append``
    normally fits an array, but a keyed append writes under the acting actor on
    an object/json state; an update carries no key, so it describes such a
    write only when its declaring process's append effect on the state is keyed.
    """
    allowed = MODEL_EFFECT_VALUE_TYPES.get(op)
    keyed_append = False
    if op == "append" and value_type in KEYED_APPEND_VALUE_TYPES and process is not None:
        keyed_append = any(
            isinstance(effect, Mapping)
            and str(effect.get("field")) == state_id
            and str(effect.get("op", "set")) == "append"
            and effect.get("key") is not None
            for effect in process.state_effects or ()
        )
        if keyed_append:
            allowed = KEYED_APPEND_VALUE_TYPES
    if allowed is None or value_type in allowed:
        return None
    if op == "increment":
        expected = "an integer or number"
    elif op == "put":
        expected = "an object or json"
    elif op == "append" and value_type in KEYED_APPEND_VALUE_TYPES:
        expected = "an array, or an object/json state its declaring process appends with a key"
    else:
        expected = "an array"
    return (
        f"DOMAIN_UPDATE_TYPE_INVALID: update {index} on state '{state_id}' uses op '{op}', "
        f"which fits {expected}, not the state's value_type '{value_type}'"
    )


def _validate_domain_updates(domain: DomainSpec, openness: OpennessSpec) -> list[dict[str, str]]:
    """Refuse an update whose op its state cannot hold or no process performs.

    ``domain.updates`` says which process changes a state and with which op. The
    runtime checks writes against ``openness.processes.<id>.state_effects``, so
    an entry naming a process that declares no effect on its state -- or an
    effect on it with a different op -- describes a change nobody makes: the
    state keeps its initial value for the whole run, and whatever reads it -- a
    ranking counter, a stored concern -- stays at that value in every round.
    ``STATE_NEVER_WRITTEN`` warns about the state alone and does not catch it.
    The op must also fit the state's declared ``value_type``: the first domain
    draft wrote a stated repost count as an ``increment`` on the ``posts``
    array, and the runtime turned the list into a number.
    """
    processes = {str(process.id): process for process in openness.processes}
    state_types = {str(state.id): str(state.value_type) for state in domain.states}
    errors: list[dict[str, str]] = []
    for index, update in enumerate(domain.updates):
        state_id = str(update.state)
        op = str(update.op)
        declared_by = update.declared_by
        process = processes.get(str(declared_by)) if declared_by is not None else None
        value_type = state_types.get(state_id)
        if value_type is not None:
            type_problem = _update_type_problem(index, state_id, op, value_type, process)
            if type_problem is not None:
                errors.append(
                    {
                        "code": "DOMAIN_UPDATE_TYPE_INVALID",
                        "severity": "error",
                        "dependency_section": "domain",
                        "path": f"domain.updates.{index}",
                        "message": type_problem,
                    }
                )
        if declared_by is None:
            continue
        process_id = str(declared_by)
        if process is None:
            errors.append(
                {
                    "code": "DOMAIN_UPDATE_UNPERFORMED",
                    "severity": "error",
                    "dependency_section": "domain",
                    "path": f"domain.updates.{index}",
                    "message": (
                        f"DOMAIN_UPDATE_UNPERFORMED: update {index} on state '{state_id}' "
                        f"for op '{op}' is declared by '{process_id}', but no such process "
                        f"is declared in openness.processes; no process performs the update"
                    ),
                }
            )
            continue
        performed = [
            effect_op
            for field, effect_op in declared_ops(process.model_dump(mode="json"))
            if field == state_id
        ]
        if op in performed:
            continue
        if performed:
            names = ", ".join(f"'{name}'" for name in sorted(set(performed)))
            errors.append(
                {
                    "code": "DOMAIN_UPDATE_UNPERFORMED",
                    "severity": "error",
                    "dependency_section": "domain",
                    "path": f"domain.updates.{index}",
                    "message": (
                        f"DOMAIN_UPDATE_UNPERFORMED: update {index} on state '{state_id}' "
                        f"is declared by process '{process_id}', which performs {names} on "
                        f"'{state_id}', not '{op}'; no process performs the update as declared"
                    ),
                }
            )
            continue
        errors.append(
            {
                "code": "DOMAIN_UPDATE_UNPERFORMED",
                "severity": "error",
                "dependency_section": "domain",
                "path": f"domain.updates.{index}",
                "message": (
                    f"DOMAIN_UPDATE_UNPERFORMED: update {index} on state '{state_id}' "
                    f"for op '{op}' is declared by process '{process_id}', which declares "
                    f"no state effect on '{state_id}'; the state would never change"
                ),
            }
        )
    return errors


def _advise_unwritten_states(domain: DomainSpec, openness: OpennessSpec) -> list[dict[str, Any]]:
    """Flag a declared state nothing writes, naming fixed initial data apart."""
    written = {
        str(effect.get("field"))
        for process in openness.processes
        for effect in process.state_effects or ()
        if isinstance(effect, Mapping) and effect.get("field")
    }
    seeded = str(getattr(domain.initialization, "state_field", "") or "")
    advisories: list[dict[str, Any]] = []
    for state in domain.states:
        state_id = str(state.id)
        if state_id in written or state_id == seeded:
            continue
        if state.initial is not None:
            message = (
                f"state '{state_id}' is declared with an initial value and no process effect "
                "writes it; it keeps its declared initial value for the whole run, which is "
                "right for fixed data and wrong if a process was meant to write it"
            )
        else:
            message = (
                f"state '{state_id}' is declared but no process effect writes it and "
                "initialization does not seed it; anything reading it, including a "
                "theory feedback sourced from it, gets its initial value forever"
            )
        advisories.append(
            {
                "code": "STATE_NEVER_WRITTEN",
                "severity": "warning",
                "path": f"domain.states.{state_id}",
                "message": message,
            }
        )
    return advisories


TRIGGER_KEYS = frozenset({"phase", "repeat", "type", "predicate", "event"})
TRIGGER_TYPES = frozenset({"phase", "condition", "event"})
# The scheduler resolves ordering from these two and nothing else.
DEPENDENCY_KEYS = frozenset({"after", "delay"})


def _validate_dependencies(openness: OpennessSpec) -> list[dict[str, str]]:
    """Refuse a dependency key the scheduler never reads.

    Ordering within a round comes from ``dependencies.after``. A block written
    ``{requires: [...], same_round_results_visible: true}`` states the round's
    chain clearly to a reader and says nothing to the scheduler, which then runs
    the processes in whatever order it likes -- distribution before publication,
    settlement before anyone has read anything. The study completes, every
    declared step having run, and measures nothing.
    """
    errors: list[dict[str, str]] = []
    for process in openness.processes:
        block = process.dependencies if isinstance(process.dependencies, dict) else {}
        unknown = sorted(set(block) - DEPENDENCY_KEYS)
        if not unknown:
            continue
        hint = (
            " (ordering is declared with 'after')"
            if any(key in {"requires", "depends_on", "needs"} for key in unknown)
            else ""
        )
        errors.append(
            {
                "code": "DEPENDENCY_KEY_UNKNOWN",
                "severity": "error",
                "path": f"openness.processes.{process.id}.dependencies",
                "message": (
                    f"dependencies declares {', '.join(unknown)}, which the scheduler never "
                    f"reads; it reads only {', '.join(sorted(DEPENDENCY_KEYS))}{hint}"
                ),
            }
        )
    return errors


def _validate_triggers(openness: OpennessSpec) -> list[dict[str, str]]:
    """Refuse a trigger the scheduler cannot read.

    The scheduler reads exactly five keys, and it compares ``phase`` against the
    current round as a number. A trigger written ``{phase: round, rounds: 1-40}``
    reads perfectly well to a person and puts the string "round" where an integer
    belongs: the run dies on its first scheduling pass with a TypeError that
    names neither the process nor the declaration. Any other key -- ``rounds``
    most of all -- is simply never consulted, so a schedule written that way is
    silently the default one.
    """
    errors: list[dict[str, str]] = []
    for process in openness.processes:
        trigger = process.trigger if isinstance(process.trigger, dict) else {}
        if not trigger:
            continue
        where = f"openness.processes.{process.id}.trigger"
        phase = trigger.get("phase")
        if phase is not None and not isinstance(phase, int) or isinstance(phase, bool):
            errors.append(
                {
                    "code": "TRIGGER_PHASE_INVALID",
                    "severity": "error",
                    "path": where,
                    "message": (
                        f"trigger phase is {phase!r}; it must be the integer round the "
                        "process first runs in. To run in particular rounds, use "
                        "{type: condition, predicate: {path: protocol.phase, op: in, "
                        "value: [...]}}"
                    ),
                }
            )
        kind = trigger.get("type")
        for code, bad, message in (
            (
                "TRIGGER_TYPE_UNKNOWN",
                kind is not None and kind not in TRIGGER_TYPES,
                f"trigger type is {kind!r}; the scheduler gates only on "
                f"{', '.join(sorted(TRIGGER_TYPES))}, so any other type runs every round",
            ),
            (
                "TRIGGER_PREDICATE_IGNORED",
                "predicate" in trigger and kind != "condition",
                "trigger declares a predicate without type: condition; the scheduler reads "
                "it only for a condition trigger, so the process would run every round",
            ),
            (
                "TRIGGER_EVENT_IGNORED",
                "event" in trigger and kind != "event",
                "trigger names an event without type: event; the scheduler reads it only "
                "for an event trigger, so the process would run every round",
            ),
            (
                "TRIGGER_EVENT_MISSING",
                kind == "event" and not trigger.get("event"),
                "trigger type is event but names no event; the process would never run",
            ),
        ):
            if bad:
                errors.append(
                    {"code": code, "severity": "error", "path": where, "message": message}
                )
        unknown = sorted(set(trigger) - TRIGGER_KEYS)
        if unknown:
            errors.append(
                {
                    "code": "TRIGGER_KEY_UNKNOWN",
                    "severity": "error",
                    "path": where,
                    "message": (
                        f"trigger declares {', '.join(unknown)}, which the scheduler never "
                        f"reads; it reads only {', '.join(sorted(TRIGGER_KEYS))}"
                    ),
                }
            )
    return errors


def _validate_datasets(
    outcomes: Any, domain: DomainSpec, openness: OpennessSpec
) -> list[dict[str, str]]:
    """Refuse a dataset the materialiser would build empty or fail on after the run."""
    from .outcome_plan import ARITHMETIC_OPS, COMPARISON_OPS, DATASET_CONDITION_OPS

    declared = {
        "artifact_type": {str(item.id) for item in domain.artifacts},
        "state": {str(item.id) for item in domain.states},
        "process": {str(item.id) for item in openness.processes},
    }
    errors: list[dict[str, str]] = []

    def refuse(code: str, dataset_id: str, part: str, message: str) -> None:
        errors.append(
            {
                "code": code,
                "severity": "error",
                "path": f"outcomes.datasets.{dataset_id}.{part}",
                "message": message,
            }
        )

    for dataset in outcomes.datasets:
        dataset_id = str(dataset.id)
        for key, known in declared.items():
            name = getattr(dataset.source, key)
            if name is not None and str(name) not in known:
                refuse(
                    "DATASET_SOURCE_UNKNOWN",
                    dataset_id,
                    f"source.{key}",
                    f"dataset '{dataset_id}' reads {key} '{name}', which is not declared, "
                    "so it would be an empty table; declared: "
                    f"{', '.join(sorted(known)) or 'none'}",
                )
        for step in dataset.fields:
            tables = {"arithmetic": (ARITHMETIC_OPS, "add"), "comparison": (COMPARISON_OPS, "eq")}
            table, default = tables.get(step.op, ({}, ""))
            if table and (step.operator or default) not in table:
                refuse(
                    "DATASET_OPERATOR_UNKNOWN",
                    dataset_id,
                    f"fields.{step.name}",
                    f"field '{step.name}' uses {step.op} operator '{step.operator}', which "
                    f"the materialiser does not implement; it has {', '.join(sorted(table))}",
                )
            condition_op = str((step.condition or {}).get("op", "eq"))
            matched = DATASET_CONDITION_OPS
            if step.op == "conditional" and condition_op not in matched:
                refuse(
                    "DATASET_OPERATOR_UNKNOWN",
                    dataset_id,
                    f"fields.{step.name}",
                    f"field '{step.name}' conditions on operator '{condition_op}', which "
                    f"the materialiser does not implement; it has {', '.join(sorted(matched))}",
                )
    return errors


def _validate_outcomes(outcomes: Any, domain: DomainSpec) -> list[dict[str, str]]:
    """Refuse an outcome the evaluator would skip, or evaluate as something else.

    The evaluator reads a small grammar and ignores everything outside it: an
    unknown source yields no rows, an unread aggregation key falls back to a
    count, and an aggregation with no field is skipped. The clickbait study
    declared ten outcomes that way; none was computed as written.
    """
    from .outcome_plan import (
        OUTCOME_AGGREGATION_KEYS,
        OUTCOME_AGGREGATION_OPS,
        OUTCOME_BUILTIN_SOURCES,
        OUTCOME_JOIN_KEYS,
        OUTCOME_MISSINGNESS_KEYS,
        OUTCOME_MISSINGNESS_POLICIES,
        OUTCOME_WINDOW_KEYS,
    )

    known_sources = (
        set(OUTCOME_BUILTIN_SOURCES)
        | {str(dataset.id) for dataset in outcomes.datasets}
        | {str(artifact.id) for artifact in domain.artifacts}
    )
    errors: list[dict[str, str]] = []

    def refuse(outcome_id: str, part: str, message: str, code: str) -> None:
        errors.append(
            {
                "code": code,
                "severity": "error",
                "path": f"outcomes.outcomes.{outcome_id}.{part}",
                "message": message,
            }
        )

    for outcome in outcomes.outcomes:
        oid = str(outcome.id)
        sources = outcome.source if isinstance(outcome.source, list) else [outcome.source]
        if len(sources) != 1:
            refuse(
                oid,
                "source",
                f"an outcome reads exactly one source; only the first of {sources} would be read",
                "OUTCOME_SOURCE_UNKNOWN",
            )
        join = outcome.join
        if isinstance(join, dict):
            unread = sorted(set(join) - OUTCOME_JOIN_KEYS)
            if unread:
                refuse(
                    oid,
                    "join",
                    f"join keys {unread} are never read; a join is {{left, right, on}}",
                    "OUTCOME_KEY_UNREAD",
                )
            for side, default in (("left", "events"), ("right", "artifacts")):
                name = str(join.get(side, default))
                if name not in known_sources:
                    refuse(
                        oid,
                        f"join.{side}",
                        f"join {side} '{name}' is not a source",
                        "OUTCOME_SOURCE_UNKNOWN",
                    )
        elif str(sources[0]) not in known_sources:
            refuse(
                oid,
                "source",
                f"source '{sources[0]}' is neither a built-in source "
                f"({', '.join(sorted(OUTCOME_BUILTIN_SOURCES))}), a declared artifact nor a "
                "dataset declared in outcomes.datasets, so it has no rows",
                "OUTCOME_SOURCE_UNKNOWN",
            )
        aggregation = outcome.aggregation or {}
        unread = sorted(set(aggregation) - OUTCOME_AGGREGATION_KEYS)
        if unread:
            refuse(
                oid,
                "aggregation",
                f"aggregation keys {unread} are never read; an aggregation is {{op, field}}",
                "OUTCOME_KEY_UNREAD",
            )
        op = aggregation.get("op", aggregation.get("type", aggregation.get("operation", "count")))
        if op not in OUTCOME_AGGREGATION_OPS:
            refuse(
                oid,
                "aggregation.op",
                f"aggregation '{op}' is not computed; use one of "
                f"{', '.join(sorted(OUTCOME_AGGREGATION_OPS))}, and derive anything else "
                "from the exported datasets",
                "OUTCOME_AGGREGATION_UNSUPPORTED",
            )
        if op != "count" and not (aggregation.get("field") or aggregation.get("select")):
            refuse(
                oid,
                "aggregation.field",
                f"a {op} needs a field; without one the outcome is skipped",
                "OUTCOME_FIELD_MISSING",
            )
        missingness = outcome.missingness or {}
        unread = sorted(set(missingness) - OUTCOME_MISSINGNESS_KEYS)
        if unread:
            refuse(
                oid,
                "missingness",
                f"missingness keys {unread} are never read",
                "OUTCOME_KEY_UNREAD",
            )
        policy = missingness.get("policy", "exclude")
        if policy not in OUTCOME_MISSINGNESS_POLICIES:
            refuse(
                oid,
                "missingness.policy",
                f"missingness policy '{policy}' is not applied; "
                f"use {' or '.join(sorted(OUTCOME_MISSINGNESS_POLICIES))}",
                "OUTCOME_KEY_UNREAD",
            )
        window = outcome.window or {}
        unread = sorted(set(window) - OUTCOME_WINDOW_KEYS)
        if unread:
            refuse(
                oid,
                "window",
                f"window keys {unread} are never read; a window is {{time_field, start, end}}",
                "OUTCOME_KEY_UNREAD",
            )
    return errors


def _uses_dropped_value(path: Any) -> bool:
    """Whether a plan path reads the artifact ``value`` column that is removed.

    ``value`` and ``value.rows`` both miss once that column is gone. A field
    the dataset itself creates under another name does not.
    """
    text = "" if path is None else str(path)
    return text == "value" or text.startswith("value.")


def _advise_dropped_artifact_value(outcomes: Any) -> list[dict[str, Any]]:
    """Warn when a plan reads the payload ``value`` column of an artifact dataset.

    That copy is removed when the dataset is built, before explode and derived
    fields. Selecting it yields None and no error. The artifact's own column is
    the declared artifact id (for a scalar) or the spread fields (for a record).
    A fields step that *creates* a column named ``value`` is a new column and is
    not this warning.
    """
    warnings: list[dict[str, Any]] = []

    def warn(path: str, message: str) -> None:
        warnings.append(
            {
                "code": "ARTIFACT_VALUE_DROPPED",
                "severity": "warning",
                "path": path,
                "message": message,
            }
        )

    datasets = getattr(outcomes, "datasets", None) or []
    produces_value: set[str] = set()
    for dataset in datasets:
        if getattr(getattr(dataset, "source", None), "kind", None) != "artifacts":
            continue
        dataset_id = str(dataset.id)
        produced = False
        where = f"outcomes.datasets.{dataset_id}"
        for step in dataset.fields:
            reads = [step.field, step.with_field]
            condition = step.condition if isinstance(step.condition, dict) else {}
            reads.append(condition.get("field"))
            if any(_uses_dropped_value(item) for item in reads) and not produced:
                warn(
                    f"{where}.fields.{step.name}",
                    f"dataset '{dataset_id}' reads 'value', which is removed when an "
                    "artifact dataset is built; select the declared artifact id or its "
                    "spread fields",
                )
            if step.name == "value":
                produced = True
        if _uses_dropped_value(dataset.explode) and not produced:
            warn(
                f"{where}.explode",
                f"dataset '{dataset_id}' explodes 'value', which is removed when an "
                "artifact dataset is built",
            )
        for predicate in dataset.where:
            if _uses_dropped_value(predicate.field) and not produced:
                warn(
                    f"{where}.where",
                    f"dataset '{dataset_id}' filters on 'value', which is removed when an "
                    "artifact dataset is built",
                )
        if any(_uses_dropped_value(key) for key in dataset.deduplicate_on) and not produced:
            warn(
                f"{where}.deduplicate_on",
                f"dataset '{dataset_id}' deduplicates on 'value', which is removed when an "
                "artifact dataset is built",
            )
        if produced:
            produces_value.add(dataset_id)
    dropped = {
        str(dataset.id)
        for dataset in datasets
        if getattr(getattr(dataset, "source", None), "kind", None) == "artifacts"
        and str(dataset.id) not in produces_value
    }
    for outcome in getattr(outcomes, "outcomes", None) or []:
        sources = outcome.source if isinstance(outcome.source, list) else [outcome.source]
        if len(sources) != 1 or str(sources[0]) not in dropped:
            continue
        aggregation = outcome.aggregation or {}
        selected = aggregation.get("field") or aggregation.get("select")
        if _uses_dropped_value(selected):
            warn(
                f"outcomes.outcomes.{outcome.id}.aggregation.field",
                f"outcome '{outcome.id}' aggregates 'value' from an artifact dataset, "
                "and that column is removed when the dataset is built; select the "
                "declared artifact id or its spread fields",
            )
        for predicate in outcome.filters:
            if isinstance(predicate, dict) and (
                _uses_dropped_value(predicate.get("field"))
                or any(_uses_dropped_value(key) for key in predicate)
            ):
                warn(
                    f"outcomes.outcomes.{outcome.id}.filters",
                    f"outcome '{outcome.id}' filters on 'value' from an artifact dataset, "
                    "and that column is removed when the dataset is built",
                )
        if any(_uses_dropped_value(key) for key in (outcome.grouping or [])):
            warn(
                f"outcomes.outcomes.{outcome.id}.grouping",
                f"outcome '{outcome.id}' groups on 'value' from an artifact dataset, "
                "and that column is removed when the dataset is built",
            )
    return warnings


def _validate_run_length(protocol: Any, warnings: list[dict[str, Any]]) -> list[dict[str, str]]:
    """Refuse a declared run length or termination the engine would not honour.

    The runtime takes the run length from ``time_model.end`` only when it is a
    whole number, and never reads ``termination``: ``end: 12.0`` compiled clean
    and the run went on to the default 100 rounds, a model call in every one.
    """
    errors: list[dict[str, str]] = []
    time_model = protocol.time_model
    # Every type, not only rounds: the run takes phase_start and phase_end
    # from time_model whatever its type, so `type: event, start: 2, end: 1`
    # compiled clean and completed with no events at all.
    if time_model is None:
        return errors

    def whole(value: Any) -> bool:
        return isinstance(value, int) and not isinstance(value, bool)

    for name in ("start", "end"):
        value = getattr(time_model, name)
        if value is not None and not whole(value):
            errors.append(
                {
                    "code": "TIME_MODEL_INVALID",
                    "severity": "error",
                    "path": f"protocol.time_model.{name}",
                    "message": (
                        f"time_model.{name} is {value!r}; a run advances in whole steps, "
                        "and any other value is ignored at run time"
                    ),
                }
            )
    start, end = time_model.start, time_model.end
    if whole(start) and start < 0 or whole(end) and end < 0:
        errors.append(
            {
                "code": "TIME_MODEL_INVALID",
                "severity": "error",
                "path": "protocol.time_model",
                "message": "a run counts its steps from 0 up; start and end must not be negative",
            }
        )
    elif whole(start) and whole(end) and start > end:
        # The run loops over range(start, end + 1), so an inverted interval ran
        # no rounds at all and reported completed: a study succeeding on nothing.
        errors.append(
            {
                "code": "TIME_MODEL_INVALID",
                "severity": "error",
                "path": "protocol.time_model",
                "message": (
                    f"time_model runs from round {start} to round {end}, which contains no "
                    "rounds; start must not come after end"
                ),
            }
        )
    step = getattr(time_model, "step", None)
    if step is not None and step != 1:
        # Nothing reads step: a run advances one round at a time whatever it says,
        # so a package declaring step 2 would run twice the rounds it described.
        errors.append(
            {
                "code": "TIME_MODEL_INVALID",
                "severity": "error",
                "path": "protocol.time_model.step",
                "message": (
                    f"time_model.step is {step!r}, but rounds always advance by 1; omit step "
                    "or set it to 1"
                ),
            }
        )
    if time_model.end is None:
        warnings.append(
            {
                "code": "TIME_MODEL_END_DEFAULT",
                "severity": "warning",
                "path": "protocol.time_model.end",
                "message": "no time_model.end is declared, so a run stops after 100 rounds",
            }
        )
    for index, rule in enumerate(protocol.termination):
        where = f"protocol.termination.{index}"
        supported = (
            isinstance(rule, dict)
            and rule.get("type") == "end_time"
            and set(rule) <= {"type", "at", "early_stopping"}
            and not rule.get("early_stopping")
        )
        if not supported:
            errors.append(
                {
                    "code": "TERMINATION_UNSUPPORTED",
                    "severity": "error",
                    "path": where,
                    "message": (
                        f"termination {rule!r} is not read by the engine; a run ends at "
                        "time_model.end, and the only termination it honours is "
                        "{type: end_time, at: <time_model.end>}"
                    ),
                }
            )
        elif rule.get("at") != time_model.end:
            errors.append(
                {
                    "code": "TERMINATION_UNSUPPORTED",
                    "severity": "error",
                    "path": where,
                    "message": (
                        f"termination ends at {rule.get('at')!r} but time_model.end is "
                        f"{time_model.end!r}; the run ends at time_model.end"
                    ),
                }
            )
    return errors


RETRY_POLICY_KEYS = frozenset({"max_attempts", "failure_policy", "fallback_outputs"})
FAILURE_POLICIES = frozenset({"fail_run", "use_declared_fallback", "skip_with_event"})


def _validate_retry_policies(openness: OpennessSpec) -> list[dict[str, str]]:
    """Refuse a retry policy the runtime would read differently than it says.

    The runtime reads max_attempts, failure_policy and fallback_outputs. The
    clickbait detector declared on_exhausted: record-missing, which nothing
    reads: a failed detection failed the whole run instead of being recorded as
    missing.
    """
    errors: list[dict[str, str]] = []
    for process in openness.processes:
        policy = process.retry_policy or {}
        where = f"openness.processes.{process.id}.retry_policy"

        def refuse(message: str, where: str = where) -> None:
            errors.append(
                {
                    "code": "RETRY_POLICY_INVALID",
                    "severity": "error",
                    "path": where,
                    "message": message,
                }
            )

        unread = sorted(set(policy) - RETRY_POLICY_KEYS)
        if unread:
            refuse(
                f"retry_policy keys {unread} are never read; a retry policy is "
                f"{{{', '.join(sorted(RETRY_POLICY_KEYS))}}}"
            )
        attempts = policy.get("max_attempts", 1)
        if isinstance(attempts, bool) or not isinstance(attempts, int) or attempts < 1:
            refuse(f"max_attempts is {attempts!r}; it must be a whole number of at least 1")
        failure = policy.get("failure_policy", "fail_run")
        if failure not in FAILURE_POLICIES:
            refuse(
                f"failure_policy '{failure}' is not applied; use one of "
                f"{', '.join(sorted(FAILURE_POLICIES))}"
            )
        fallback = policy.get("fallback_outputs")
        if failure == "use_declared_fallback" and not isinstance(fallback, dict):
            refuse("failure_policy use_declared_fallback needs fallback_outputs to substitute")
    return errors


def _validate_retention(openness: OpennessSpec) -> list[dict[str, str]]:
    """Refuse a retention value the engine does not read as keep or purge.

    Retention was matched as a substring, so "never-purge-this" purged every raw
    provider body of its process; an unknown value now fails at compile.
    """
    from .persistence import RETENTION_KEEP, RETENTION_PURGE

    errors: list[dict[str, str]] = []
    for process in openness.processes:
        retention = process.trace_policy.retention
        if retention is None or retention in RETENTION_KEEP | RETENTION_PURGE:
            continue
        errors.append(
            {
                "code": "RETENTION_UNKNOWN",
                "severity": "error",
                "path": f"openness.processes.{process.id}.trace_policy.retention",
                "message": (
                    f"retention '{retention}' is not a value the engine reads; use one of "
                    f"{', '.join(sorted(RETENTION_PURGE))} to purge raw provider responses, "
                    f"or {', '.join(sorted(RETENTION_KEEP))} to keep them"
                ),
            }
        )
    return errors


def _phase_lists(predicate: Any) -> list[list[Any]]:
    """The value lists of every `protocol.phase in [...]` inside a predicate."""
    if isinstance(predicate, Mapping):
        found = []
        if predicate.get("path") == "protocol.phase" and predicate.get("op") == "in":
            value = predicate.get("value")
            if isinstance(value, list):
                found.append(value)
        for key in ("all", "any"):
            for item in predicate.get(key) or ():
                found.extend(_phase_lists(item))
        found.extend(_phase_lists(predicate.get("not")))
        return found
    return []


def _advise_unsupported_model_providers(models: ModelsSpec) -> list[dict[str, Any]]:
    """Warn about every package model whose provider a run would refuse.

    ``_build_executors`` refuses a provider it has no adapter for, but only when
    a run starts; the guided draft and a hand-written ``models.yaml`` were
    therefore silent until then. The check reads only the package and uses the
    run's own list, so it never reports a provider the run accepts.
    """
    supported = ", ".join(sorted(SUPPORTED_MODEL_PROVIDERS))
    return [
        {
            "code": "MODEL_PROVIDER_UNSUPPORTED",
            "severity": "warning",
            "path": f"/models/{model.id}/provider",
            "message": (
                f"model '{model.id}' names provider '{model.provider}', which GENESIS "
                "has no adapter for; a run would refuse it with MODEL_PROVIDER. "
                f"Supported providers are {supported}."
            ),
        }
        for model in models.models
        if model.provider not in SUPPORTED_MODEL_PROVIDERS
    ]


def _advise_rounds_without_repeat(openness: OpennessSpec) -> list[dict[str, Any]]:
    """Warn when a trigger lists several rounds but is not declared to repeat.

    A condition trigger without `repeat: true` fires once, the first time its
    predicate holds, so every later round in the list is ignored. The clickbait
    reflection named rounds 3, 6, ..., 39 and ran in round 3 only; creators were
    handed that one reflection at every later stage.
    """
    warnings: list[dict[str, Any]] = []
    for process in openness.processes:
        trigger = process.trigger if isinstance(process.trigger, dict) else {}
        if trigger.get("type") != "condition" or trigger.get("repeat"):
            continue
        rounds = [value for value in _phase_lists(trigger.get("predicate")) if len(value) > 1]
        if rounds:
            warnings.append(
                {
                    "code": "TRIGGER_ROUNDS_WITHOUT_REPEAT",
                    "severity": "warning",
                    "path": f"openness.processes.{process.id}.trigger",
                    "message": (
                        f"the trigger lists rounds {rounds[0]} but does not declare "
                        "repeat: true, so it fires once, in the first of them; add "
                        "repeat: true to run in each"
                    ),
                }
            )
    return warnings


def _advise_engine_fields_left_to_model(openness: OpennessSpec) -> list[dict[str, Any]]:
    """Warn when a model process leaves the actor id or round for the model to write.

    A generative or semantic-evaluator process with actors declares outputs whose
    schemas live with experiment design, after openness. At openness the section
    alone says whether an output's ``actor_fields`` (and, on a repeating trigger,
    ``phase_fields``) are declared. When one is missing, the model rather than
    the engine would fill the acting actor's id or the round that study code joins
    on. The warning reads only the openness section: it never needs the schema,
    the domain or the models.
    """
    model_modes = {"generative", "semantic-evaluator"}
    warnings: list[dict[str, Any]] = []
    for process in openness.processes:
        if process.executor.mode not in model_modes or process.actors is None:
            continue
        trigger = process.trigger if isinstance(process.trigger, dict) else {}
        repeating = bool(trigger.get("repeat"))
        paired = isinstance(process.actors, ActorSelector) and process.actors.per is not None
        roles = _process_actor_roles(process)
        for output in process.outputs:
            base = f"openness.processes.{process.id}.outputs.{output.artifact_type}"
            if not output.actor_fields:
                if paired:
                    names = " and ".join(roles)
                    form = (
                        "actor_fields: {<field>: <role>} naming each role "
                        f"the process declares ({names})"
                    )
                else:
                    form = "actor_fields: [<field>]"
                warnings.append(
                    {
                        "code": "OUTPUT_ENGINE_FIELD_UNDECLARED",
                        "severity": "warning",
                        "path": f"{base}.actor_fields",
                        "message": (
                            f"process '{process.id}' output '{output.artifact_type}' "
                            "declares no actor_fields, so the model, not the engine, "
                            "would fill the acting actor's id; declare "
                            f"{form} so the engine writes it"
                        ),
                    }
                )
            if repeating and not output.phase_fields:
                warnings.append(
                    {
                        "code": "OUTPUT_ENGINE_FIELD_UNDECLARED",
                        "severity": "warning",
                        "path": f"{base}.phase_fields",
                        "message": (
                            f"process '{process.id}' output '{output.artifact_type}' "
                            "declares no phase_fields on a repeating trigger, so the "
                            "model, not the engine, would fill the round; declare "
                            "phase_fields: [<field>] so the engine writes it"
                        ),
                    }
                )
    return warnings


def _process_actor_roles(process: Any) -> tuple[str, ...]:
    """The role name of each position in a process's actor groups."""
    actors = getattr(process, "actors", None)
    if actors is None:
        return ()
    roles = [str(getattr(actors, "role", "actor") or "actor")]
    per = getattr(actors, "per", None)
    if per is not None:
        roles.append(str(getattr(per, "role", "per") or "per"))
    return tuple(roles)


def _actor_role_problems(process: Any, names: Any) -> list[str]:
    """Refuse actor fields whose form does not match the process's actor roles.

    A paired process has two actors, so a bare list of field names has no way to
    say which id it means; an unpaired one has a single role, so a mapping may
    only name that role.
    """
    roles = _process_actor_roles(process)
    if not roles:
        return []
    if isinstance(names, Mapping):
        problems = []
        unknown = sorted({str(role) for role in names.values() if str(role) not in roles})
        if unknown:
            problems.append(
                f"actor fields name role(s) {', '.join(unknown)}, but process "
                f"'{process.id}' declares {', '.join(roles)}"
            )
        named = [str(role) for role in names.values()]
        repeated = sorted({role for role in named if named.count(role) > 1})
        if repeated:
            # Both fields would receive the same actor and the other id would be
            # lost, so the declaration cannot mean what it says.
            problems.append(
                f"actor fields name role(s) {', '.join(repeated)} more than once; each "
                "field must take a different role, or the other actor's id is lost"
            )
        return problems
    if len(roles) > 1:
        return [
            f"process '{process.id}' pairs actors ({', '.join(roles)}), so each actor "
            "field must name the role it takes rather than being a bare list"
        ]
    return []


def _advise_reads_many_writes_one(openness: OpennessSpec, root: Path) -> list[dict[str, Any]]:
    """Warn when a process reads every instance of an artifact but answers with one record.

    A fan-out process that reads an artifact written once per actor, yet writes a
    single record naming one instance (`<artifact>_id`) with no list field, drops
    its reaction to the others.
    """

    def fans_out(process: Any) -> bool:
        return isinstance(process.actors, ActorSelector) and process.actors.fan_out

    fans = {
        process.id: fans_out(process) and getattr(process.actors, "per", None) is None
        for process in openness.processes
    }
    writers = {
        output.artifact_type: process
        for process in openness.processes
        if fans_out(process)
        for output in process.outputs
    }
    catalog = _schema_catalog(root)
    warnings: list[dict[str, Any]] = []
    for process in openness.processes:
        if not fans[process.id]:
            continue
        for artifact in process.inputs:
            writer = writers.get(artifact)
            if writer is None or writer.id == process.id:
                continue
            field = f"{artifact.replace('-', '_')}_id"
            for output in process.outputs:
                schema = catalog.get(output.schema_ref)
                properties = schema.get("properties") if isinstance(schema, dict) else None
                if not isinstance(schema, dict) or schema.get("type") != "object":
                    continue
                if not isinstance(properties, dict) or field not in properties:
                    continue
                # The engine writes this field per actor, so each actor answers for its own.
                if field in (output.actor_fields or []):
                    continue
                if any(
                    isinstance(p, dict) and p.get("type") == "array" for p in properties.values()
                ):
                    continue
                warnings.append(
                    {
                        "code": "READS_MANY_WRITES_ONE",
                        "severity": "warning",
                        "path": f"openness.processes.{process.id}.outputs",
                        "message": (
                            f"'{process.id}' reads every '{artifact}' written by "
                            f"'{writer.id}' but answers with one record naming one "
                            f"instance ('{field}'); the rest get no reaction. Give it a turn "
                            "per instance (actors.per) or a list output to answer every one"
                        ),
                    }
                )
                break
    return warnings


def _validate_engine_fields(openness: OpennessSpec, source: Path) -> list[dict[str, str]]:
    """Refuse an actor or phase field the engine could not write as declared."""
    catalog = _schema_catalog(source)
    kinds = {
        "actor_fields": ("an actor id", {"string"}),
        "phase_fields": ("a round", {"integer", "number"}),
    }
    errors: list[dict[str, str]] = []
    for process in openness.processes:
        for output in process.outputs:
            schema = catalog.get(output.schema_ref)
            properties = schema.get("properties") if isinstance(schema, dict) else None
            closed = isinstance(schema, dict) and schema.get("additionalProperties") is False
            for kind, (what, types) in kinds.items():
                names = getattr(output, kind) or []
                if not names:
                    continue
                where = f"openness.processes.{process.id}.outputs.{output.artifact_type}.{kind}"
                problems = []
                if kind == "actor_fields" and process.actors is None:
                    problems.append(
                        f"process '{process.id}' declares actor fields but no actors, "
                        "so there is no actor id to write"
                    )
                if kind == "actor_fields":
                    problems.extend(_actor_role_problems(process, names))
                fields: dict[str, Any] = properties if isinstance(properties, dict) else {}
                # A closed schema with no properties block admits no field at all,
                # so it is checked too; skipping it let the run fail mid-way.
                for name in names if (fields or closed) else ():
                    declared = fields.get(name)
                    declared_type = declared.get("type") if isinstance(declared, dict) else None
                    # A type may be a list (["string", "null"]); the field can hold
                    # the engine's value when any listed type does.
                    if isinstance(declared_type, list):
                        admitted = bool({str(item) for item in declared_type} & types)
                    else:
                        admitted = declared_type is None or declared_type in types
                    if declared is None and closed:
                        problems.append(f"schema '{output.schema_ref}' has no field '{name}'")
                    elif not admitted:
                        problems.append(
                            f"'{name}' is typed {declared_type!r} in schema "
                            f"'{output.schema_ref}', but {what} is {' or '.join(sorted(types))}"
                        )
                errors.extend(
                    {
                        "code": "OUTPUT_ENGINE_FIELD_INVALID",
                        "severity": "error",
                        "path": where,
                        "message": problem,
                    }
                    for problem in problems
                )
    return errors


# The envelope _load_empirical_data wraps an imported asset in.
EMPIRICAL_ENVELOPE = frozenset({"origin", "data_source", "rows"})

# The shape a state id must have. A source's first segment names a state, so a
# segment that cannot have this shape is not a state id, and openness, which
# owns the source, has to refuse it -- including when the state is seeded
# empirically and its ``state_field`` used as the source. The pattern is
# ``StableId``'s, so the check and the model cannot drift apart.
STATE_ID_PATTERN = STABLE_ID_PATTERN
_STATE_ID = re.compile(STATE_ID_PATTERN)


def _state_id_suggestion(segment: str) -> str:
    """The conforming state id closest to ``segment``, or '' when none exists.

    An openness draft may use a display name for a state -- ``official_accounts``
    for the state id ``official-accounts``. Lowercasing and folding each run
    outside ``[a-z0-9]`` into one ``-`` recovers the id its author meant. When
    the result still cannot be a state id (it starts with a digit, or is empty),
    there is no id to suggest and the caller states the pattern instead.
    """
    candidate = re.sub(r"[^a-z0-9]+", "-", segment.lower()).strip("-")
    return candidate if _STATE_ID.fullmatch(candidate) else ""


def _actor_source_not_state_id(source: str, root: str, path: str, *, per: bool) -> dict[str, str]:
    """Refuse a source whose first segment can never be a state id."""
    suggestion = _state_id_suggestion(root)
    if suggestion:
        fix = f"name it '{suggestion}' so it can name a declared state"
    else:
        fix = f"no conforming id can be suggested; state ids match {STATE_ID_PATTERN}"
    kind = "per source" if per else "actor source"
    # A one-segment source *is* its root, so "starts from" would name it twice;
    # a dotted source's root differs and carries information.
    if source == root:
        refused = f"{kind} '{source}' is not a state id; {fix}"
    else:
        refused = f"{kind} '{source}' starts from '{root}', which is not a state id; {fix}"
    return {
        # The approval path renders only the message, not the code, so the
        # message names the code; otherwise the refusal would not say which
        # check refused it.
        "code": "ACTOR_SOURCE_NOT_STATE_ID",
        "severity": "error",
        "path": path,
        "message": f"ACTOR_SOURCE_NOT_STATE_ID: {refused}",
    }


def _validate_actor_sources(
    domain: DomainSpec, openness: OpennessSpec, warnings: list[dict[str, Any]] | None = None
) -> list[dict[str, str]]:
    """Refuse an actor selector whose source names no declared state.

    ``expand_actor_instances`` resolves ``actors.source`` as a dotted path into
    run state, so a source naming nothing raises once the run has started and
    the build has been paid for. The usual mistake is naming the collection
    rather than the state that holds it -- ``creators`` where the state is
    ``population`` and the path is ``population.creators``.

    A source whose first segment does not match ``STATE_ID_PATTERN`` is not a
    state id, even when it names an empirically seeded state: a seeded state
    used as an actor source must have a kebab-case ``state_field``. That is
    refused before the declared-state check, with its own code and no dependency
    on the domain, so openness reports it as a blocking error rather than
    deferring it to a later stage that can only rename the state.
    """
    warnings = [] if warnings is None else warnings
    states = {str(state.id) for state in domain.states}
    # A state's declared initial names the keys it starts with. A process may
    # add one before the draw, so this cannot refuse -- but naming a collection
    # that is not there is the mistake this check exists for, and saying so at
    # compile time beats aborting before round one.
    declared_keys = {
        str(state.id): set(state.initial)
        for state in domain.states
        if isinstance(state.initial, Mapping) and state.initial
    }
    # Only an empirical initialization wraps its state in the {origin,
    # data_source, rows} envelope. A researcher-mode package that names a
    # state_field keeps the state it declares, so treating it as an envelope
    # refused an actor source the runtime resolves from the declared initial.
    empirical = str(getattr(domain.initialization, "mode", "") or "") == "empirical"
    seeded = str(getattr(domain.initialization, "state_field", "") or "") if empirical else ""
    if seeded:
        states.add(seeded)
    errors: list[dict[str, str]] = []
    for process in openness.processes:
        actors = process.actors
        per = getattr(actors, "per", None) if actors is not None else None
        per_source = getattr(per, "source", None) if per is not None else None
        if isinstance(per_source, str) and per_source:
            # The segment after the root is the outer actor's own id, bound at
            # expansion; only the root has to be a state declared up front.
            per_root = per_source.partition(".")[0]
            if "${" not in per_root and not _STATE_ID.fullmatch(per_root):
                # The root is the state; a ``${actor}`` root binds a later
                # segment and is not a state id to check here.
                errors.append(
                    _actor_source_not_state_id(
                        per_source,
                        per_root,
                        f"openness.processes.{process.id}.actors.per.source",
                        per=True,
                    )
                )
            elif per_root not in states:
                known = ", ".join(sorted(states)) or "none"
                if per_source == per_root:
                    refused = f"per source '{per_source}' is not a declared state"
                else:
                    refused = (
                        f"per source '{per_source}' starts from '{per_root}', "
                        "which is not a declared state"
                    )
                errors.append(
                    {
                        "code": "ACTOR_SOURCE_UNKNOWN",
                        "severity": "error",
                        "dependency_section": "domain",
                        "path": f"openness.processes.{process.id}.actors.per.source",
                        "message": (
                            f"{refused} (declared: {known}); name the state that holds "
                            "each actor's own records"
                        ),
                    }
                )
        source = getattr(actors, "source", None) if actors is not None else None
        if not isinstance(source, str) or not source:
            continue
        root, _, rest = source.partition(".")
        if not _STATE_ID.fullmatch(root):
            # A first segment that cannot be a state id is openness's fault,
            # not the domain's: refuse it here and do not also report that no
            # state declares it, which would point at the later stage.
            errors.append(
                _actor_source_not_state_id(
                    source,
                    root,
                    f"openness.processes.{process.id}.actors.source",
                    per=False,
                )
            )
            continue
        if root in states:
            # An empirically seeded state holds a fixed envelope -- origin,
            # data_source, rows -- so a deeper path into it is decidable even
            # though a deeper path into ordinary state is not. Naming the
            # collection directly ('population.creators') resolves to nothing
            # and aborts the run before its first round.
            first = rest.split(".", 1)[0] if rest else ""
            if rest and root != seeded and first and first not in declared_keys.get(root, {first}):
                warnings.append(
                    {
                        "code": "ACTOR_SOURCE_UNDECLARED_KEY",
                        "severity": "warning",
                        "dependency_section": "domain",
                        "path": f"openness.processes.{process.id}.actors.source",
                        "message": (
                            f"actor source '{source}' reads '{first}' from state '{root}', "
                            f"whose declared initial holds "
                            f"{', '.join(sorted(declared_keys[root]))}; unless a process writes "
                            "it first, the run aborts before its first round"
                        ),
                    }
                )
            if rest and root == seeded and rest.split(".", 1)[0] not in EMPIRICAL_ENVELOPE:
                errors.append(
                    {
                        "code": "ACTOR_SOURCE_UNKNOWN",
                        "severity": "error",
                        "dependency_section": "domain",
                        "path": f"openness.processes.{process.id}.actors.source",
                        "message": (
                            f"actor source '{source}' reads '{rest}' from the empirically "
                            f"seeded state '{root}', which holds only "
                            f"{', '.join(sorted(EMPIRICAL_ENVELOPE))}; the records are under "
                            f"'{root}.rows'"
                        ),
                    }
                )
            continue
        known = ", ".join(sorted(states)) or "none"
        if source == root:
            refused = f"actor source '{source}' is not a declared state"
        else:
            refused = f"actor source '{source}' starts from '{root}', which is not a declared state"
        errors.append(
            {
                "code": "ACTOR_SOURCE_UNKNOWN",
                "severity": "error",
                "dependency_section": "domain",
                "path": f"openness.processes.{process.id}.actors.source",
                "message": (
                    f"{refused} (declared: {known}); name the state that holds the records, "
                    "as a dotted path if they are nested"
                ),
            }
        )
    return errors


def _state_effect_not_state_id(process_id: str, field: str, path: str) -> dict[str, str]:
    """Refuse a state-effect field that can never name a declared state."""
    suggestion = _state_id_suggestion(field)
    if suggestion:
        fix = f"name it '{suggestion}' so it can name a declared state"
    else:
        fix = f"no conforming id can be suggested; state ids match {STATE_ID_PATTERN}"
    return {
        # The approval path renders only the message, not the code, so the
        # message names the code; otherwise the refusal would not say which
        # check refused it.
        "code": "STATE_EFFECT_NOT_STATE_ID",
        "severity": "error",
        "path": path,
        "message": (
            f"STATE_EFFECT_NOT_STATE_ID: process '{process_id}' declares state effect "
            f"field '{field}', which is not a state id; {fix}"
        ),
    }


def _validate_state_effects(openness: OpennessSpec) -> list[dict[str, str]]:
    """Refuse a state-effect field that is not a state id.

    ``domain.states`` holds ``StableId`` ids, so a state-effect field that is not
    lowercase kebab-case names a state the domain can never declare, and the run
    can never perform the effect. Openness owns the field, so the refusal carries
    no ``dependency_section``: the openness preview and approval see it as a
    blocking error instead of deferring it to the domain stage, which could only
    report that no such state exists.

    Only a mapping effect has a ``field``; a bare-string effect is refused by the
    schema before this check runs, so it is left alone here.
    """
    errors: list[dict[str, str]] = []
    for process in openness.processes:
        for effect in process.state_effects or ():
            if not isinstance(effect, Mapping):
                continue
            field = effect.get("field")
            if not isinstance(field, str) or not field:
                continue
            if _STATE_ID.fullmatch(field):
                continue
            errors.append(
                _state_effect_not_state_id(
                    str(process.id),
                    field,
                    f"openness.processes.{process.id}.state_effects",
                )
            )
    return errors


def _validate_inert_deterministic_processes(openness: OpennessSpec) -> list[dict[str, Any]]:
    """Refuse a deterministic process that declares work its executor cannot do.

    The mode's executor returns ``{}``. A package may intend to supply the
    callable as a run-time override, and says so with
    ``executor.supplied_at_run_time: true``; without either, every declared
    output goes unproduced and every declared effect writes from nothing,
    silently. The error names the process and both ways to produce its work.
    """
    errors: list[dict[str, Any]] = []
    for process in openness.processes:
        if process.executor.mode != "deterministic":
            continue
        if process.executor.supplied_at_run_time:
            continue
        declared = []
        if process.outputs:
            declared.append(f"{len(process.outputs)} output(s)")
        if process.state_effects:
            declared.append(f"{len(process.state_effects)} state effect(s)")
        if not declared:
            continue
        errors.append(
            {
                "code": "EXECUTOR_INERT",
                "severity": "error",
                "path": f"openness.processes.{process.id}.executor",
                "message": (
                    f"process '{process.id}' declares {' and '.join(declared)} but its "
                    "deterministic executor produces nothing; bind mode 'computational' "
                    "with parameters.entry_point in module:attribute form, or mark the "
                    "executor supplied_at_run_time: true when the run supplies the "
                    "callable as an executor override"
                ),
            }
        )
    return errors


def _advise_dead_context_policies(
    domain: DomainSpec, openness: OpennessSpec
) -> list[dict[str, Any]]:
    """Flag a declared context policy no process binds.

    A policy is only ever reached through a process's ``context_policy``, so an
    unbound one grants nothing to anybody. On its own that is merely dead, but
    it is the visible half of a real failure: the process the policy was written
    for is bound to some *other* policy, and is therefore seeing something the
    author never intended it to see. A detector written a title-and-body policy
    and left bound to the broad platform policy still compiles, still validates,
    and quietly reads the outcomes it is supposed to be measuring.
    """
    bound = {str(process.context_policy) for process in openness.processes}
    advisories: list[dict[str, Any]] = []
    for policy in domain.visibility:
        policy_id = str(getattr(policy, "id", ""))
        if not policy_id or policy_id in bound:
            continue
        advisories.append(
            {
                "code": "CONTEXT_POLICY_UNBOUND",
                "severity": "warning",
                "path": f"domain.visibility.{policy_id}",
                "message": (
                    f"context policy '{policy_id}' is bound by no process, so it grants "
                    "nothing; check whether a process meant to use it is bound to a "
                    "different policy, or remove it"
                ),
            }
        )
    return advisories


def _advise_unfed_feedback_slots(domain: DomainSpec, theory: TheorySpec) -> list[dict[str, Any]]:
    """Flag a ``feedback.<slot>`` allowance the theory never fills.

    The opposite direction is already an error: a declared feedback binding whose
    consumer policy does not allow its slot would inject into a view nobody can
    read. This direction is the leftover -- a slot allowed, and scoped, and
    capped, that no binding writes to, so it reads as a live channel and is not.
    """
    declared = {
        str(binding.execution.context_slot)
        for binding in theory.feedback
        if binding.execution is not None and binding.execution.context_slot
    }
    advisories: list[dict[str, Any]] = []
    for policy in domain.visibility:
        policy_id = str(getattr(policy, "id", ""))
        for path in policy.allow or ():
            name = str(path)
            if not name.startswith("feedback.") or name == "feedback":
                continue
            slot = name.split(".", 1)[1]
            if slot in declared:
                continue
            advisories.append(
                {
                    "code": "FEEDBACK_SLOT_UNFED",
                    "severity": "warning",
                    "path": f"domain.visibility.{policy_id}.allow/{name}",
                    "message": (
                        f"policy '{policy_id}' allows feedback slot '{slot}', but no theory "
                        "feedback declares that context_slot, so nothing is ever injected "
                        "there"
                    ),
                }
            )
    return advisories


def _resolvable_condition_paths(protocol: Mapping[str, Any]) -> set[str]:
    """The ``condition.…`` paths a protocol's expanded conditions make readable.

    Raises ``ValueError`` exactly as ``expand_protocol_conditions`` does, so a
    caller that cannot read the protocol reports its own refusal instead.
    """
    resolvable: set[str] = set()
    for condition in expand_protocol_conditions(protocol):
        for key, value in condition.items():
            if key == "factors" and isinstance(value, Mapping):
                resolvable.update(f"condition.factors.{name}" for name in value)
            else:
                resolvable.add(f"condition.{key}")
    return resolvable


_OPERATION_KEYS: dict[str, frozenset[str]] = {
    "route": frozenset({"id", "op", "from", "item_key", "relation", "select", "writes"}),
    "aggregate": frozenset({"id", "op", "from", "where", "group_by", "aggregates", "writes"}),
    "rank": frozenset({"id", "op", "from", "where", "order_by", "k", "writes"}),
}


def _validate_operations_processes(loaded: dict[str, Any]) -> list[dict[str, str]]:
    """Refuse a malformed or undeclared ``mode: operations`` process at compile.

    The runtime's ``OperationsExecutor`` used to be the first check, when a run
    built its executors: a malformed list, an unknown op, a forward result
    reference or an undeclared write failed only then, and route's grammar
    failed only at the first invocation. This mirrors the build's refusals (and
    T3's stricter route, key and ``item_key`` rules) at compile, reporting every
    problem with its code and path so an author sees them together.
    """
    from .runtime import (
        _AGGREGATE_OPS,
        _OPERATION_NAMESPACE_ROOTS,
        CONTEXT_ROOTS,
        CORE_OPERATIONS,
        OperationsExecutor,
        _validate_condition,
    )

    errors: list[dict[str, str]] = []
    domain = loaded["domain"]
    domain_states = {str(state.id) for state in domain.states}
    state_value_types = {
        str(state.id): str(getattr(state, "value_type", "object")) for state in domain.states
    }
    resolved_policies = {
        str(policy.get("id")): policy for policy in _resolve_context_policies(domain)
    }
    try:
        condition_paths: set[str] | None = _resolvable_condition_paths(
            loaded["protocol"].model_dump(mode="json")
        )
    except ValueError:
        condition_paths = None

    def add(code: str, path: str, message: str, *, dependency_section: str = "openness") -> None:
        errors.append(
            {
                "code": code,
                "severity": "error",
                "dependency_section": dependency_section,
                "path": path,
                "message": message,
            }
        )

    def one_actor_per_invocation(process: Any) -> bool:
        actors = process.actors
        if actors is None:
            return False
        if isinstance(actors, list):
            return bool(actors)
        return bool(getattr(actors, "fan_out", True)) and getattr(actors, "per", None) is None

    def fans_out(process: Any) -> bool:
        actors = process.actors
        if actors is None:
            return False
        if isinstance(actors, list):
            return bool(actors)
        return bool(getattr(actors, "fan_out", True))

    def known_source(source: str, input_ids: set[str]) -> bool:
        roots = (
            "events",
            "feedback",
            "exchanges",
            "actor.ids",
            "phase",
            "protocol.phase",
            "time",
        )
        if any(source == root or source.startswith(f"{root}.") for root in roots):
            return True
        if source == "inputs" or source.startswith("inputs."):
            return bool(input_ids)
        if source == "artifacts" or source.startswith("artifacts."):
            parts = source.split(".")
            return len(parts) >= 2 and parts[1] in input_ids
        if source == "state" or source.startswith("state."):
            parts = source.split(".")
            if len(parts) >= 2 and parts[1] in domain_states:
                return True
        for state in domain_states:
            if source == state or source.startswith(f"{state}."):
                return True
        if source == "condition" or source.startswith("condition."):
            if condition_paths is None:
                return True
            return any(source == path or source.startswith(f"{path}.") for path in condition_paths)
        return False

    def read_admitted(source: str, allows: tuple[str, ...]) -> bool:
        for free in ("actor.ids", "phase", "protocol.phase", "time"):
            if source == free or source.startswith(f"{free}."):
                return True
        if source == "artifacts" or source.startswith("artifacts."):
            return any(entry == "inputs" or entry.startswith("inputs.") for entry in allows)
        if _path_equals_or_beneath(source, allows):
            return True
        # Compile admits a state read under the other spelling only when the run
        # would fall back to it: the path names a declared state, no allow entry
        # in the written spelling lies strictly beneath it (a narrower entry
        # there wins at run and delivers less than the other spelling), and the
        # runtime offers the fallback for it (not under a namespace's own root).
        namespaced = source.startswith("state.")
        parts = source.split(".")
        if namespaced:
            if len(parts) < 2:
                return False
            state_name = parts[1]
            # ContextEngine reads an allow entry rooted at CONTEXT_ROOTS as that
            # namespace, not as a state with the same name, so it is not the
            # state's other spelling.
            if state_name in CONTEXT_ROOTS:
                return False
        else:
            state_name = parts[0]
            if state_name in _OPERATION_NAMESPACE_ROOTS:
                return False
        if state_name not in domain_states:
            return False
        if any(entry.startswith(f"{source}.") for entry in allows):
            return False
        other = source[6:] if namespaced else f"state.{source}"
        return _path_equals_or_beneath(other, allows)

    def list_state_name(source: str) -> str | None:
        if source in domain_states:
            return source
        if source.startswith("state."):
            candidate = source.removeprefix("state.")
            if candidate in domain_states:
                return candidate
        return None

    safety = OperationsExecutor._safe_path

    for process in loaded["openness"].processes:
        if process.executor.mode != "operations":
            continue
        parameters = getattr(process.executor, "parameters", None) or {}
        input_ids = {str(item) for item in (process.inputs or ())}
        allows = _effective_context_allows(process, resolved_policies)
        one_actor = one_actor_per_invocation(process)
        process_fans_out = fans_out(process)

        def unknown_source_is_domain_caused(source_text: str) -> bool:
            roots = (
                "events",
                "feedback",
                "exchanges",
                "actor.ids",
                "phase",
                "protocol.phase",
                "time",
                "inputs",
                "artifacts",
                "condition",
            )
            return not any(
                source_text == root or source_text.startswith(f"{root}.") for root in roots
            )

        def check_source(
            path: str, source_text: str, process_inputs: set[str], process_allows: tuple[str, ...]
        ) -> None:
            if not known_source(source_text, process_inputs):
                add(
                    "OPERATION_SOURCE_UNKNOWN",
                    path,
                    f"'{source_text}' names no declared state, process input or context path",
                    dependency_section=(
                        "domain" if unknown_source_is_domain_caused(source_text) else "openness"
                    ),
                )
            elif not read_admitted(source_text, process_allows):
                add(
                    "OPERATION_READ_NOT_ALLOWED",
                    path,
                    f"reads '{source_text}', which the process context policy does not admit",
                    dependency_section="domain",
                )

        def _check_where_reads(
            operation: Mapping[str, Any],
            operation_path: str,
            process_allows: tuple[str, ...],
        ) -> None:
            checked: set[str] = set()
            for raw_path in _predicate_paths(operation.get("where")):
                path = str(raw_path)
                if path == "record" or path.startswith("record.") or path in checked:
                    continue
                checked.add(path)
                if not read_admitted(path, process_allows):
                    add(
                        "OPERATION_READ_NOT_ALLOWED",
                        f"{operation_path}.where",
                        f"reads '{path}', which the process context policy does not admit",
                        dependency_section="domain",
                    )

        base = f"openness.processes.{process.id}.executor.parameters"
        if not isinstance(parameters, Mapping):
            add(
                "OPERATION_PARAMETERS_INVALID",
                f"{base}.operations",
                "operations executor requires a mapping with an 'operations' list",
            )
            continue
        operations = parameters.get("operations")
        if not isinstance(operations, list) or not operations:
            add(
                "OPERATION_PARAMETERS_INVALID",
                f"{base}.operations",
                "operations executor requires a non-empty 'operations' list",
            )
        for key in parameters:
            if key != "operations":
                add(
                    "OPERATION_PARAMETERS_INVALID",
                    f"{base}.{key}",
                    f"unknown executor parameter '{key}'; the operations executor takes only "
                    "'operations'",
                )
        if not isinstance(operations, list):
            continue

        declared_outputs = {
            str(getattr(output, "artifact_type", output)) for output in (process.outputs or ())
        }
        declared_effects: list[tuple[str, str, Any]] = []
        for effect in process.state_effects or ():
            if isinstance(effect, str):
                declared_effects.append((effect, "set", None))
            elif isinstance(effect, Mapping) and effect.get("field") is not None:
                declared_effects.append(
                    (
                        str(effect["field"]),
                        str(effect.get("op", "set")),
                        effect.get("key"),
                    )
                )

        seen_ids: set[str] = set()
        for index, operation in enumerate(operations):
            op_path = f"{base}.operations.{index}"
            if not isinstance(operation, Mapping):
                add(
                    "OPERATION_PARAMETERS_INVALID",
                    op_path,
                    f"operations entry {index} must be a mapping",
                )
                continue
            op_value = operation.get("op")
            op = op_value if isinstance(op_value, str) else ""
            if op not in CORE_OPERATIONS:
                described = f"'{op_value}'" if "op" in operation else "no 'op'"
                add(
                    "OPERATION_UNKNOWN",
                    op_path,
                    f"unsupported operation {described}; expected one of "
                    f"{', '.join(CORE_OPERATIONS)}",
                )
            else:
                allowed = _OPERATION_KEYS[op]
                for key in operation:
                    if key not in allowed:
                        add(
                            "OPERATION_PARAMETERS_INVALID",
                            f"{op_path}.{key}",
                            f"unknown key '{key}' for a {op} operation",
                        )
            new_id: str | None = None
            if "id" in operation:
                raw_id = operation.get("id")
                if not isinstance(raw_id, str) or not raw_id:
                    add(
                        "OPERATION_PARAMETERS_INVALID",
                        f"{op_path}.id",
                        "operation id must be a non-empty string",
                    )
                else:
                    if raw_id in seen_ids:
                        add(
                            "OPERATION_PARAMETERS_INVALID",
                            f"{op_path}.id",
                            f"duplicate operation id '{raw_id}'",
                        )
                    new_id = raw_id
            source = operation.get("from")
            if not isinstance(source, str) or not source:
                add(
                    "OPERATION_PARAMETERS_INVALID",
                    f"{op_path}.from",
                    "operation requires a non-empty string 'from'",
                )
            elif source.startswith("result:"):
                ref = source.split(":", 1)[1]
                if ref not in seen_ids:
                    add(
                        "OPERATION_RESULT_UNKNOWN",
                        f"{op_path}.from",
                        f"'{source}' names no earlier operation",
                    )
            else:
                check_source(f"{op_path}.from", source, input_ids, allows)
            if op == "route":
                if not one_actor:
                    add(
                        "OPERATION_ACTOR_REQUIRED",
                        op_path,
                        "route requires exactly one acting actor per invocation",
                    )
                item_key = operation.get("item_key")
                if not safety(item_key):
                    add(
                        "OPERATION_PARAMETERS_INVALID",
                        f"{op_path}.item_key",
                        "route requires a safe dotted 'item_key' path",
                    )
                if "select" in operation:
                    select = operation.get("select")
                    if (
                        not isinstance(select, list)
                        or not select
                        or any(not safety(path) for path in select)
                    ):
                        add(
                            "OPERATION_PARAMETERS_INVALID",
                            f"{op_path}.select",
                            "route 'select' must be a non-empty list of safe dotted paths",
                        )
                relation = operation.get("relation")
                if not isinstance(relation, Mapping):
                    add(
                        "OPERATION_RELATION_INVALID",
                        f"{op_path}.relation",
                        "route requires a relation mapping",
                    )
                else:
                    relation_base = f"{op_path}.relation"
                    relation_source = relation.get("from")
                    if not isinstance(relation_source, str) or not relation_source:
                        add(
                            "OPERATION_RELATION_INVALID",
                            f"{relation_base}.from",
                            "route relation requires a non-empty string 'from'",
                        )
                    elif relation_source.startswith("result:"):
                        ref = relation_source.split(":", 1)[1]
                        if ref not in seen_ids:
                            add(
                                "OPERATION_RESULT_UNKNOWN",
                                f"{relation_base}.from",
                                f"'{relation_source}' names no earlier operation",
                            )
                    else:
                        check_source(f"{relation_base}.from", relation_source, input_ids, allows)
                        list_state = list_state_name(relation_source)
                        if (
                            list_state is not None
                            and state_value_types.get(list_state) == "array"
                            and "list_field" not in relation
                        ):
                            add(
                                "OPERATION_RELATION_INVALID",
                                f"{relation_base}.list_field",
                                f"relation over list state '{list_state}' requires 'list_field'",
                            )
                    if relation.get("keyed_by") not in ("item", "actor"):
                        add(
                            "OPERATION_RELATION_INVALID",
                            f"{relation_base}.keyed_by",
                            "route relation 'keyed_by' must be 'item' or 'actor'",
                        )
                    for field in ("id_field", "list_field"):
                        if field in relation and not safety(relation.get(field)):
                            add(
                                "OPERATION_RELATION_INVALID",
                                f"{relation_base}.{field}",
                                f"route relation '{field}' must be a safe dotted path",
                            )
                    for key in relation:
                        if key not in {"from", "keyed_by", "id_field", "list_field"}:
                            add(
                                "OPERATION_RELATION_INVALID",
                                f"{relation_base}.{key}",
                                f"unknown route relation key '{key}'",
                            )
            elif op == "aggregate":
                if "where" in operation:
                    try:
                        _validate_condition(operation.get("where"))
                    except ValueError as exc:
                        add("OPERATION_PREDICATE_INVALID", f"{op_path}.where", str(exc))
                    _check_where_reads(operation, op_path, allows)
                group_by = operation.get("group_by")
                if not safety(group_by):
                    add(
                        "OPERATION_AGGREGATE_INVALID",
                        f"{op_path}.group_by",
                        "aggregate requires a safe dotted 'group_by' path",
                    )
                aggregates = operation.get("aggregates")
                if not isinstance(aggregates, list) or not aggregates:
                    add(
                        "OPERATION_AGGREGATE_INVALID",
                        f"{op_path}.aggregates",
                        "aggregate requires a non-empty 'aggregates' list",
                    )
                else:
                    names: set[str] = set()
                    for entry_index, entry in enumerate(aggregates):
                        entry_path = f"{op_path}.aggregates.{entry_index}"
                        if not isinstance(entry, Mapping):
                            add(
                                "OPERATION_AGGREGATE_INVALID",
                                entry_path,
                                "aggregate entry must be a mapping",
                            )
                            continue
                        name = entry.get("name")
                        if not isinstance(name, str) or not name:
                            add(
                                "OPERATION_AGGREGATE_INVALID",
                                f"{entry_path}.name",
                                "aggregate entry requires a name",
                            )
                        elif name == "key":
                            add(
                                "OPERATION_AGGREGATE_INVALID",
                                f"{entry_path}.name",
                                "aggregate name 'key' is reserved for the group key",
                            )
                        else:
                            if name in names:
                                add(
                                    "OPERATION_AGGREGATE_INVALID",
                                    f"{entry_path}.name",
                                    f"duplicate aggregate name '{name}'",
                                )
                            names.add(name)
                        aggregate_op = entry.get("op")
                        if aggregate_op not in _AGGREGATE_OPS:
                            add(
                                "OPERATION_AGGREGATE_INVALID",
                                f"{entry_path}.op",
                                f"unknown aggregate op '{aggregate_op}'",
                            )
                        elif aggregate_op != "count" and not safety(entry.get("field")):
                            add(
                                "OPERATION_AGGREGATE_INVALID",
                                f"{entry_path}.field",
                                f"aggregate '{name}' requires a safe dotted 'field' path",
                            )
            elif op == "rank":
                if "where" in operation:
                    try:
                        _validate_condition(operation.get("where"))
                    except ValueError as exc:
                        add("OPERATION_PREDICATE_INVALID", f"{op_path}.where", str(exc))
                    _check_where_reads(operation, op_path, allows)
                order_by = operation.get("order_by")
                if not isinstance(order_by, list) or not order_by:
                    add(
                        "OPERATION_ORDER_INVALID",
                        f"{op_path}.order_by",
                        "rank requires a non-empty 'order_by' list",
                    )
                else:
                    for entry_index, entry in enumerate(order_by):
                        entry_path = f"{op_path}.order_by.{entry_index}"
                        if not isinstance(entry, Mapping):
                            add(
                                "OPERATION_ORDER_INVALID",
                                entry_path,
                                "order_by entry must be a mapping",
                            )
                            continue
                        if not safety(entry.get("field")):
                            add(
                                "OPERATION_ORDER_INVALID",
                                f"{entry_path}.field",
                                "order_by entry requires a safe dotted 'field' path",
                            )
                        if entry.get("direction") not in ("asc", "desc"):
                            add(
                                "OPERATION_ORDER_INVALID",
                                f"{entry_path}.direction",
                                "order_by entry requires direction 'asc' or 'desc'",
                            )
                if "k" in operation:
                    k = operation.get("k")
                    if not isinstance(k, int) or isinstance(k, bool) or k <= 0:
                        add(
                            "OPERATION_LIMIT_INVALID",
                            f"{op_path}.k",
                            "rank 'k' must be a positive integer",
                        )
            writes = operation.get("writes")
            if writes is not None:
                if not isinstance(writes, list):
                    add(
                        "OPERATION_PARAMETERS_INVALID",
                        f"{op_path}.writes",
                        "operation writes must be a list",
                    )
                else:
                    for write_index, write in enumerate(writes):
                        write_path = f"{op_path}.writes.{write_index}"
                        if not isinstance(write, Mapping):
                            add(
                                "OPERATION_PARAMETERS_INVALID",
                                write_path,
                                "operation write must be a mapping",
                            )
                            continue
                        for key in write:
                            if key not in {"output", "state", "op", "key"}:
                                add(
                                    "OPERATION_PARAMETERS_INVALID",
                                    f"{write_path}.{key}",
                                    f"unknown write key '{key}'",
                                )
                        has_output = "output" in write
                        has_state = "state" in write
                        if has_output == has_state:
                            add(
                                "OPERATION_PARAMETERS_INVALID",
                                write_path,
                                "operation write must name exactly one of 'output' or 'state'",
                            )
                            continue
                        if has_output:
                            artifact = str(write["output"])
                            if artifact not in declared_outputs:
                                add(
                                    "OPERATION_WRITE_UNDECLARED",
                                    write_path,
                                    f"undeclared output '{artifact}'",
                                )
                            continue
                        state = str(write["state"])
                        state_op_value = write.get("op", "set")
                        state_op = str(state_op_value)
                        key_present = "key" in write
                        key_value = write.get("key")
                        if not isinstance(state_op_value, str) or state_op_value not in (
                            "set",
                            "put",
                            "append",
                        ):
                            add(
                                "OPERATION_PARAMETERS_INVALID",
                                f"{write_path}.op",
                                "state write op must be 'set', 'put' or 'append', not "
                                f"'{state_op_value}'",
                            )
                        if key_present and key_value != "actor":
                            add(
                                "OPERATION_PARAMETERS_INVALID",
                                f"{write_path}.key",
                                f"state write key must be 'actor', not '{key_value}'",
                            )
                        elif state_op_value in ("put", "append") and not key_present:
                            add(
                                "OPERATION_PARAMETERS_INVALID",
                                f"{write_path}.key",
                                f"state write op '{state_op}' requires key 'actor'",
                            )
                        if state_op_value == "set" and key_present:
                            add(
                                "OPERATION_PARAMETERS_INVALID",
                                f"{write_path}.key",
                                "state write with op 'set' takes no key",
                            )
                        matched = any(
                            field == state and declared_op == state_op and declared_key == key_value
                            for field, declared_op, declared_key in declared_effects
                        )
                        if state not in domain_states or not matched:
                            key_text = f" and key '{key_value}'" if key_value is not None else ""
                            add(
                                "OPERATION_WRITE_UNDECLARED",
                                write_path,
                                f"undeclared state write to '{state}' with op '{state_op}'"
                                f"{key_text}",
                                dependency_section=(
                                    "domain" if state not in domain_states else "openness"
                                ),
                            )
                        if not one_actor and key_value == "actor":
                            add(
                                "OPERATION_ACTOR_REQUIRED",
                                write_path,
                                "a keyed state write requires exactly one acting actor per "
                                "invocation",
                            )
                        if (
                            process_fans_out
                            and state_op_value == "set"
                            and state_value_types.get(state) in {"object", "json"}
                        ):
                            add(
                                "OPERATION_WHOLE_WRITE_CONFLICT",
                                write_path,
                                f"whole 'set' of {state_value_types.get(state)} state '{state}' "
                                "in a fanned-out process conflicts with sibling writes",
                                dependency_section="domain",
                            )
            if new_id is not None:
                seen_ids.add(new_id)
    return errors


def _validate_condition_factors(loaded: dict[str, Any]) -> list[dict[str, str]]:
    """Refuse a ``condition.<factor>`` path naming no declared factor.

    Such a predicate resolves to nothing and is therefore false in every round
    and every cell -- so the gate it guards never opens, silently. The study
    still runs and still reports, and the treatment simply never arrives: the
    result reads as "no effect" rather than as a broken package.
    """
    protocol = loaded["protocol"]
    # Derived from the same expansion the scheduler is given, never from a
    # belief about its shape. The first version of this check assumed a factor
    # sat at the top of the condition; it sits under ``factors`` whenever the
    # protocol declares factors or nests them, so the check refused the spelling
    # that fires and accepted the one that never does -- and a study whose
    # treatment never arrived still ran, still reported, and read as a null
    # result. Deriving both sides from one function is what stops that
    # recurring.
    try:
        resolvable = _resolvable_condition_paths(protocol.model_dump(mode="json"))
    except ValueError as refused:
        if str(refused).startswith("CONDITION_ID_COLLISION"):
            return [
                {
                    "code": "CONDITION_ID_COLLISION",
                    "severity": "error",
                    "dependency_section": "protocol",
                    "path": "/protocol/factors",
                    "message": str(refused).removeprefix("CONDITION_ID_COLLISION: "),
                }
            ]
        # The protocol declares both factors and explicit conditions.
        # PROTOCOL_CONDITIONS_AMBIGUOUS reports that; guessing which spelling
        # such a package would resolve is not this check's business.
        return []
    errors: list[dict[str, str]] = []

    def _check(predicate: Any, where: str) -> None:
        for path in _predicate_paths(predicate):
            text = str(path)
            if not text.startswith("condition."):
                continue
            # A deeper read into a resolvable value is fine; what cannot be
            # resolved at all is the gate that never opens.
            if any(text == known or text.startswith(f"{known}.") for known in resolvable):
                continue
            known_paths = ", ".join(sorted(resolvable)) or "none"
            errors.append(
                {
                    "code": "CONDITION_FACTOR_UNKNOWN",
                    "severity": "error",
                    "dependency_section": "protocol",
                    "path": where,
                    "message": (
                        f"reads '{text}', which resolves in no condition this "
                        f"protocol declares, so the gate it guards never opens; "
                        f"readable here: {known_paths}"
                    ),
                }
            )

    for process in loaded["openness"].processes:
        trigger = process.trigger if isinstance(process.trigger, dict) else {}
        if trigger.get("type") == "condition":
            _check(trigger.get("predicate"), f"openness.processes.{process.id}.trigger")
        for index, use in enumerate(process.measurement_use):
            _check(use.when, f"openness.processes.{process.id}.measurement_use.{index}.when")
        # A rule executor evaluates its own `when` predicates, which read the
        # condition the same way a trigger does; unchecked, a dead gate inside
        # a rule fails exactly as silently as one on the process itself.
        parameters = getattr(process.executor, "parameters", None) or {}
        for index, rule in enumerate(parameters.get("rules") or ()):
            if isinstance(rule, Mapping):
                _check(
                    rule.get("when"),
                    f"openness.processes.{process.id}.executor.parameters.rules.{index}.when",
                )
        # An operations aggregate or rank predicate reads the condition too; an
        # undeclared factor there matches no record in any cell, just as in a rule.
        if getattr(process.executor, "mode", None) == "operations":
            operations = parameters.get("operations")
            if isinstance(operations, list):
                for index, operation in enumerate(operations):
                    if isinstance(operation, Mapping):
                        _check(
                            operation.get("where"),
                            f"openness.processes.{process.id}.executor.parameters."
                            f"operations.{index}.where",
                        )
    domain = loaded["domain"]
    for policy in domain.visibility:
        for path, rule in (policy.available_when or {}).items():
            _check(rule, f"domain.visibility.{policy.id}.available_when.{path}")
    for entry in domain.availability:
        _check(entry.available_when, f"domain.availability.{entry.path}.available_when")
    return errors


def _string_values(value: Any) -> Iterator[str]:
    """Every string in a nested mapping or sequence, including list entries."""
    if isinstance(value, str):
        yield value
    elif isinstance(value, Mapping):
        for item in value.values():
            yield from _string_values(item)
    elif isinstance(value, list | tuple):
        for item in value:
            yield from _string_values(item)


def _availability_rule_paths(rule: Any) -> Iterator[str]:
    """The paths an availability rule reads, inline or under ``predicate``.

    ``_predicate_paths`` does not unwrap ``predicate``, and the runtime accepts
    both spellings, so a rule written the nested way would read as no read.
    """
    if not isinstance(rule, Mapping):
        return
    nested = rule.get("predicate")
    source = nested if isinstance(nested, Mapping) else rule
    yield from _predicate_paths(source)


def _read_paths(loaded: dict[str, Any]) -> set[str]:
    """Every path the study reads at a site the engine evaluates.

    Both ``FACTOR_UNREAD`` and ``CONDITIONS_INDISTINGUISHABLE`` count a read at
    these sites: a condition trigger's predicate, a measurement use's ``when``,
    any string in a process's ``executor.parameters`` (which carries a rule's
    ``when`` and a study-code declaration such as ``reads_condition``), a
    visibility ``allow`` entry or ``available_when`` rule, and a
    ``domain.availability`` entry's ``available_when``. Keeping the list in one
    function means a new read site is added once and both checks see it.
    """
    read: set[str] = set()

    def _collect(predicate: Any) -> None:
        read.update(str(path) for path in _predicate_paths(predicate))

    for process in loaded["openness"].processes:
        trigger = process.trigger if isinstance(process.trigger, dict) else {}
        if trigger.get("type") == "condition":
            _collect(trigger.get("predicate"))
        for use in process.measurement_use:
            _collect(use.when)
        # A rule's `when`, a state transition's operations and a computational
        # executor's own declaration all live in the free-form parameters.
        read.update(_string_values(getattr(process.executor, "parameters", None) or {}))
    domain = loaded["domain"]
    for policy in domain.visibility:
        read.update(str(path) for path in policy.allow or ())
        for rule in (policy.available_when or {}).values():
            read.update(_availability_rule_paths(rule))
    for entry in domain.availability:
        read.update(_availability_rule_paths(entry.available_when))
    return read


def _validate_factors_read(loaded: dict[str, Any]) -> list[dict[str, str]]:
    """Refuse each declared factor that nothing in the package reads.

    A factor's level reaches the engine only as ``condition.factors.<id>``. If
    the package never names that path at a site the engine evaluates -- a
    trigger, a measurement use, an availability rule, a visibility ``allow``
    entry or an executor parameter -- every cell of the design runs the same
    study, and the treatment silently never arrives. The check is syntactic: a
    factor read only inside a computational executor's code is named in that
    executor's parameters, which is the spelling the message offers.
    """
    protocol = loaded["protocol"]
    factors = [str(factor.id) for factor in protocol.factors]
    if not factors or protocol.conditions:
        # Explicit conditions declare no treatment to check, and a protocol
        # declaring both is already refused with PROTOCOL_CONDITIONS_AMBIGUOUS.
        return []
    read = _read_paths(loaded)

    def _reads(path: str, factor: str) -> bool:
        if path in {"condition", "condition.factors"}:
            return True
        named = f"condition.factors.{factor}"
        return path == named or path.startswith(f"{named}.")

    errors: list[dict[str, str]] = []
    for factor in factors:
        if any(_reads(path, factor) for path in read):
            continue
        errors.append(
            {
                "code": "FACTOR_UNREAD",
                "severity": "error",
                "dependency_section": "protocol",
                "path": "/protocol/factors",
                "message": (
                    f"factor '{factor}' is declared, but no trigger predicate, measurement "
                    "use, availability rule, visibility allow entry or executor parameter "
                    "reads it, so every cell of the design would run the same study; read it "
                    f"as condition.factors.{factor} at one of those sites, or name it in the "
                    "executor's parameters (a factor read only in study code is named there, "
                    f"for example reads_condition: [condition.factors.{factor}])"
                ),
            }
        )
    return errors


_UNREAD_CONDITION_VALUE = object()


def _condition_value(condition: Mapping[str, Any], path: str) -> Any:
    """What ``path`` resolves to in one expanded condition.

    The path's root is the condition itself, so ``condition`` is the whole
    mapping and ``condition.factors`` is its ``factors`` map. A path that
    resolves to nothing is a value in its own right, so two conditions that
    both resolve it to nothing are equal there.
    """
    value: Any = condition
    for part in path.split(".")[1:]:
        if not isinstance(value, Mapping) or part not in value:
            return _UNREAD_CONDITION_VALUE
        value = value[part]
    return value


def _condition_names(condition_ids: list[str]) -> str:
    quoted = [f"'{condition_id}'" for condition_id in condition_ids]
    if len(quoted) == 1:
        return quoted[0]
    return ", ".join(quoted[:-1]) + " and " + quoted[-1]


def _validate_conditions_indistinguishable(
    loaded: dict[str, Any],
) -> list[dict[str, str]]:
    """Refuse conditions that differ in nothing the study reads.

    A condition reaches the engine only through what the study reads of it: a
    path under ``condition`` at one of the sites ``FACTOR_UNREAD`` scans. Two
    conditions that resolve every such path to the same value are one study run
    twice, so compile refuses them with ``CONDITIONS_INDISTINGUISHABLE``. The
    conditions are the expansion the scheduler is given, so factorial and
    explicit declarations are judged the same way; a read of ``condition`` or
    ``condition.factors`` as a whole reads everything under it, and a read of
    ``condition.id`` tells every condition apart.
    """
    protocol = loaded["protocol"]
    try:
        conditions = expand_protocol_conditions(protocol.model_dump(mode="json"))
    except ValueError:
        # CONDITION_ID_COLLISION and PROTOCOL_CONDITIONS_AMBIGUOUS refuse the
        # design already; the new check adds nothing to either.
        return []
    if len(conditions) < 2:
        return []
    read_paths = sorted(
        path for path in _read_paths(loaded) if path == "condition" or path.startswith("condition.")
    )
    grouped: list[tuple[tuple[Any, ...], list[str]]] = []
    for condition in conditions:
        values = tuple(_condition_value(condition, path) for path in read_paths)
        for _existing, condition_ids in grouped:
            if _existing == values:
                condition_ids.append(str(condition.get("id", "")))
                break
        else:
            grouped.append((values, [str(condition.get("id", ""))]))
    path = "/protocol/factors" if protocol.factors else "/protocol/conditions"
    errors: list[dict[str, str]] = []
    for _values, condition_ids in grouped:
        if len(condition_ids) < 2:
            continue
        names = _condition_names(condition_ids)
        errors.append(
            {
                "code": "CONDITIONS_INDISTINGUISHABLE",
                "severity": "error",
                "dependency_section": "protocol",
                "path": path,
                "message": (
                    f"conditions {names} are indistinguishable: nothing the study reads "
                    "tells them apart, so every one of them would run the same study; "
                    "read a value that differs between them, for example condition.<key>, "
                    "at a trigger predicate, measurement use, availability rule, "
                    "visibility allow entry or executor parameter"
                ),
            }
        )
    return errors


def _validate_context_exchanges(domain: DomainSpec, openness: OpennessSpec) -> list[dict[str, str]]:
    """Refuse an exchanges path that names no process, or names one unusably.

    An allowed path that resolves to nothing is dropped in silence at run time,
    so a typo would hand the actor no history for the whole run while the
    package reads as if it had one.
    """
    process_ids = {str(process.id) for process in openness.processes}
    errors: list[dict[str, str]] = []
    for policy_id, path in _policy_allows(domain):
        parts = path.split(".")
        if parts[0] != "exchanges":
            continue
        where = f"domain.visibility.{policy_id}.allow/{path}"
        if len(parts) != 2 or not parts[1]:
            errors.append(
                {
                    "code": "CONTEXT_EXCHANGES_INVALID",
                    "severity": "error",
                    "path": where,
                    "message": "an exchanges path names one process: exchanges.<process id>",
                }
            )
        elif parts[1] not in process_ids:
            errors.append(
                {
                    "code": "CONTEXT_EXCHANGES_INVALID",
                    "severity": "error",
                    "path": where,
                    "message": (
                        f"'{parts[1]}' is not a declared process, so this path would hand the "
                        "actor no history at all"
                    ),
                }
            )
    return errors


def _advise_unbounded_exchanges(domain: DomainSpec) -> list[dict[str, Any]]:
    """Flag an exchanges path with no cap: it grows with every round."""
    advisories: list[dict[str, Any]] = []
    for policy in domain.visibility:
        raw = policy.model_dump(mode="json") if hasattr(policy, "model_dump") else policy
        if not isinstance(raw, dict):
            continue
        cardinality = raw.get("cardinality") or {}
        for path in raw.get("allow") or ():
            name = str(path)
            if name.split(".")[0] != "exchanges" or name in cardinality:
                continue
            advisories.append(
                {
                    "code": "CONTEXT_UNBOUNDED",
                    "severity": "warning",
                    "path": f"domain.visibility.{raw.get('id', '')}.allow/{name}",
                    "message": (
                        f"'{name}' grows by one exchange every round it runs; declare a "
                        "cardinality cap, or record that an unbounded history is intended"
                    ),
                }
            )
    return advisories


def _actor_record_scope_errors(
    entry: Mapping[str, Any], state_initials: Mapping[str, Any], seeded: str
) -> list[tuple[str, str]]:
    """Why an ``actor_record`` entry cannot work, as (code, message) pairs.

    The entry's shape is checked by the runtime's ``_actor_record_entry``, so a
    mapping the runtime refuses is refused here with the same reason. What only
    compile knows decides the rest: the named state must be declared (or be the
    empirical ``state_field``), the empirical envelope is only a population at
    ``state.<seeded>.rows``, and an inline ``initial`` is resolved and checked
    against the runtime's population rules for every record -- the compiler
    cannot know which records will act.

    Four codes apply: ``CONTEXT_SCOPE_INVALID`` for a malformed entry, a value
    that is not a record list or a record that cannot identify its list;
    ``CONTEXT_SCOPE_STATE_UNKNOWN`` for a state no declaration or empirical
    seed provides; ``CONTEXT_SCOPE_FIELD_UNKNOWN`` for a record without its id
    field; and ``CONTEXT_SCOPE_LIST_UNKNOWN`` for a list field that is absent
    from every record or is not a list. An entry that resolves to nothing in
    ``initial``, an ``initial`` of ``None`` and an empty list are not refused,
    because a process may write the population before the scope is read.
    """
    try:
        actor_record, path, list_field, id_field = _actor_record_entry(entry)
    except _ActorRecordError as exc:
        return [(exc.code, exc.message)]
    named, _, rest = path.partition(".")
    if named == seeded:
        # The empirical load replaces the state with the {origin, data_source,
        # rows} envelope, so only .rows names a list the runtime can read.
        if rest.partition(".")[0] != "rows":
            return [
                (
                    "CONTEXT_SCOPE_INVALID",
                    f"actor_record '{actor_record}' names the empirically seeded state "
                    f"'{named}', which holds only {', '.join(sorted(EMPIRICAL_ENVELOPE))}; "
                    f"the records are under 'state.{named}.rows'",
                )
            ]
        return []
    if named not in state_initials:
        known = ", ".join(sorted({*state_initials, seeded} - {""})) or "none"
        return [
            (
                "CONTEXT_SCOPE_STATE_UNKNOWN",
                f"actor_record '{actor_record}' starts from '{named}', which is not a "
                f"declared state (declared: {known}); name the state that holds the records",
            )
        ]
    initial = state_initials[named]
    if initial is None:
        return []
    try:
        population = initial if not rest else _resolve_path(initial, rest)
    except ValueError as exc:
        return [("CONTEXT_SCOPE_INVALID", f"actor_record '{actor_record}': {exc}")]
    if population is None:
        return []
    if not isinstance(population, list | tuple):
        return [
            (
                "CONTEXT_SCOPE_INVALID",
                f"actor_record '{actor_record}' must resolve to a list of records, "
                f"not {type(population).__name__}",
            )
        ]
    try:
        _actor_record_ids(population, actor_record=actor_record, id_field=id_field)
    except _ActorRecordError as exc:
        return [(exc.code, exc.message)]
    if population and not any(list_field in record for record in population):
        return [
            (
                "CONTEXT_SCOPE_LIST_UNKNOWN",
                f"actor_record '{actor_record}' names a population in which no record "
                f"has a '{list_field}' field",
            )
        ]
    for record in population:
        identity = str(record[id_field])
        try:
            _actor_record_values(
                record,
                actor_record=actor_record,
                list_field=list_field,
                identity=identity,
            )
        except _ActorRecordError as exc:
            return [(exc.code, exc.message)]
    return []


def _selector_problem(selector: Any, state_ids: set[str]) -> str | None:
    """Why a scope selector cannot resolve to anything, or None if it can.

    Checked by name, not only by syntax. ``stait.follows`` is a well-formed
    path; it resolves to nothing at run time and would hand every actor an
    empty view without any error.
    """
    if not isinstance(selector, str) or not selector:
        return "selector paths must be non-empty strings"
    try:
        _resolve_path({}, selector.replace("${actor}", "actor"))
    except ValueError as exc:
        return f"selector '{selector}': {exc}"
    parts = selector.split(".")
    if parts[0] == "actor":
        if selector != "actor.ids":
            return f"selector '{selector}': the actor namespace offers only 'actor.ids'"
        return None
    if parts[0] == "state":
        named = parts[1] if len(parts) > 1 else ""
        if named not in state_ids:
            return f"selector '{selector}': '{named}' is not a declared state field"
        return None
    if parts[0] == "protocol":
        if selector != "protocol.phase":
            return f"selector '{selector}': the protocol namespace offers only 'protocol.phase'"
        return None
    return (
        f"selector '{selector}': must start with 'actor.ids', 'state.<field>' or 'protocol.phase'"
    )


def _is_phase_gate(rule: Mapping[str, Any]) -> bool:
    """Whether the runtime applies a gate that reads the phase to this rule.

    Two forms count, and only the runtime's own reading of them: a round bound
    of a type it actually compares (``_is_round_bound``), or a normalised
    predicate that reads ``protocol.phase`` anywhere under ``all``/``any``/
    ``not``. A rule with no such gate leaves the item available in every round,
    so it is not a gate however much it looks like one.
    """
    if _is_round_bound(rule.get("after_round")) or _is_round_bound(rule.get("before_round")):
        return True
    predicate = rule.get("predicate")
    return isinstance(predicate, Mapping) and "protocol.phase" in set(_predicate_paths(predicate))


def _time_indexed_exposed(entry: str, marked: Mapping[str, Any]) -> tuple[str, ...]:
    """The marked states an allow entry hands over; the bare root hands over all.

    A path entry names the marked state as its state segment -- ``timeline``,
    ``state.timeline`` or any sub-path of either. The bare root ``state``
    resolves, in ``ContextEngine.build``, to the whole state mapping, so it
    exposes every marked state the domain declares.
    """
    parts = entry.split(".")
    if parts == ["state"]:
        return tuple(marked)
    named = parts[1] if parts[0] == "state" and len(parts) > 1 else parts[0]
    return (named,) if named in marked else ()


def _current_phase_scope_bound(entry: str, policy: Mapping[str, Any], state: Any) -> bool:
    """Whether the runtime filters this allow to the acting phase's record.

    The third way past ``CONTEXT_TIME_INDEXED_UNGATED``, read with the keys the
    runtime reads: the policy's ``scope[<entry>]``, its ``field`` and its
    ``in``. Every condition matters, because the runtime checks none of them.

    - The allow must name the state whole: ``timeline`` or ``state.timeline``.
      A sub-path resolves to a string, which ``_apply_scope`` returns unchanged,
      and the bare root ``state`` is never bounded by a scope.
    - The value type must be a collection the engine filters element by element:
      ``array``, ``object`` or ``json``, with ``object`` the ``StateSpec``
      default. A string, number, integer or boolean is handed over whole.
    - The scope must be keyed by that exact allow entry. The runtime looks it up
      by the entry's string, so the other spelling does nothing.
    - ``in`` must be ``protocol.phase`` alone, as the string or a one-entry
      list; a union keeps a record matching any selector.
    - ``field`` must be ``day`` or ``phase``. ``__key__`` compares mapping keys
      with a numeric phase, and any other field can keep another day's record.
    """
    if entry == "state":
        return False
    if entry not in {str(state.id), f"state.{state.id}"}:
        return False
    value_type = str(getattr(state, "value_type", "object") or "object")
    if value_type not in {"array", "object", "json"}:
        return False
    scope = policy.get("scope") or {}
    if not isinstance(scope, Mapping):
        return False
    rule = scope.get(entry)
    if not isinstance(rule, Mapping):
        return False
    if set(rule) - {"field", "in"}:
        return False
    field = rule.get("field")
    if not isinstance(field, str) or field not in {"day", "phase"}:
        return False
    selector = rule.get("in")
    if isinstance(selector, str):
        return selector == "protocol.phase"
    if isinstance(selector, list | tuple):
        return len(selector) == 1 and selector[0] == "protocol.phase"
    return False


def _validate_time_indexed_context(domain: DomainSpec) -> list[dict[str, Any]]:
    """Refuse an allow that hands a time-indexed state whole to actors ungated.

    Nothing in a state's value tells a timeline from a lookup table, so the
    domain marks the state ``indexed_by: phase`` or ``indexed_by: day``. An
    allow that exposes such a state -- naming it, a sub-path of it, or the bare
    root ``state`` -- is accepted only when the rule the runtime applies to that
    entry is a phase gate, when the policy records the entry's path in
    ``whole_view`` with the researcher's reason, or when it scopes that exact
    entry to the current phase (``_current_phase_scope_bound``). The rule
    selection, its normalisation and the round-bound type test are the runtime's
    own, so the gate compile accepts is the gate the engine enforces.

    A ``whole_view`` key the policy does not allow, or an empty reason, gates
    nothing and is refused as inert -- the same reading ``AVAILABILITY_RULE_INERT``
    gives a rule that never fires.
    """
    states = {str(state.id): state for state in domain.states}
    marked = {
        state_id: str(state.indexed_by)
        for state_id, state in states.items()
        if getattr(state, "indexed_by", None)
    }
    errors: list[dict[str, Any]] = []
    for policy in _resolve_context_policies(domain):
        policy_id = str(policy.get("id", ""))
        allow = [str(path) for path in policy.get("allow") or ()]
        redact = {str(path) for path in policy.get("redact") or ()}
        recorded = policy.get("whole_view") or {}
        recorded = dict(recorded) if isinstance(recorded, Mapping) else {}
        for key, reason in recorded.items():
            if str(key) not in allow or not str(reason or "").strip():
                why = (
                    "names a path the policy does not allow"
                    if str(key) not in allow
                    else "has no reason"
                )
                errors.append(
                    {
                        "code": "CONTEXT_WHOLE_VIEW_INERT",
                        "severity": "error",
                        "path": f"domain.visibility.{policy_id}.whole_view.{key}",
                        "message": (
                            "CONTEXT_WHOLE_VIEW_INERT: "
                            f"whole_view entry '{key}' {why}, so it records a decision "
                            "about nothing; name a path this policy's allow lists and give "
                            "the researcher's reason for handing that whole view over"
                        ),
                    }
                )
        for entry in allow:
            if entry in redact:
                continue
            exposed = _time_indexed_exposed(entry, marked)
            if not exposed:
                continue
            if entry in recorded and str(recorded.get(entry) or "").strip():
                continue
            if _is_phase_gate(context_availability_rule(policy, entry)):
                continue
            if (
                entry != "state"
                and len(exposed) == 1
                and _current_phase_scope_bound(entry, policy, states.get(exposed[0]))
            ):
                continue
            for state in exposed:
                if entry == "state":
                    message = (
                        "CONTEXT_TIME_INDEXED_UNGATED: "
                        f"policy '{policy_id}' allows the bare root 'state', so it hands the "
                        f"whole of time-indexed state '{state}' to every actor, and the rule "
                        "the runtime applies to 'state' is not a phase gate; gate the root "
                        "allow on protocol.phase in available_when, or record in whole_view "
                        "why the whole view is intended"
                    )
                else:
                    message = (
                        "CONTEXT_TIME_INDEXED_UNGATED: "
                        f"policy '{policy_id}' allows '{entry}', which hands the whole of "
                        f"time-indexed state '{state}' to actors, and the rule the runtime "
                        "applies to it is not a phase gate; gate the allow on protocol.phase "
                        "in available_when, record in whole_view why the whole view is "
                        "intended, or scope an allow that names the state whole to the "
                        "current phase with field 'day' or 'phase' in protocol.phase (the "
                        "value type must be array, object or json)"
                    )
                errors.append(
                    {
                        "code": "CONTEXT_TIME_INDEXED_UNGATED",
                        "severity": "error",
                        "dependency_section": "domain",
                        "path": f"domain.visibility.{policy_id}.allow/{entry}",
                        "message": message,
                    }
                )
    return errors


def _advise_unbounded_context(domain: DomainSpec) -> list[dict[str, Any]]:
    """Flag collection fields a policy hands over whole (CTX-008).

    Not an error: an unbounded view can be exactly the design. But it is the one
    thing that makes context grow with population rather than with anything the
    study declares, so the choice should be explicit rather than a default.

    ``state.follows`` names the same field as ``follows``; the namespace is
    resolved rather than letting the namespaced spelling escape the advisory.
    """
    collections = {
        str(state.id)
        for state in domain.states
        if str(getattr(state, "value_type", "")) in {"array", "object"}
    }
    advisories: list[dict[str, Any]] = []
    for policy in domain.visibility:
        raw = policy.model_dump(mode="json") if hasattr(policy, "model_dump") else policy
        if not isinstance(raw, dict):
            continue
        policy_id = str(raw.get("id", ""))
        scope = raw.get("scope") or {}
        cardinality = raw.get("cardinality") or {}
        aggregate = raw.get("aggregate") or {}
        recorded = raw.get("whole_view") or {}
        recorded = recorded if isinstance(recorded, Mapping) else {}
        for path in raw.get("allow") or ():
            name = str(path)
            parts = name.split(".")
            field = parts[1] if parts[0] == "state" and len(parts) > 1 else parts[0]
            if field not in collections:
                continue
            if name in scope or name in cardinality or name in aggregate:
                continue
            if name in recorded:
                # The researcher recorded that handing the whole view over is
                # intended, which is exactly what this warning asks for.
                continue
            advisories.append(
                {
                    "code": "CONTEXT_UNBOUNDED",
                    "severity": "warning",
                    "path": f"domain.visibility.{policy_id}.allow/{name}",
                    "message": (
                        f"policy '{policy_id}' hands over the whole of '{name}' to every actor; "
                        "declare a scope, a cardinality cap or an aggregate, or record that an "
                        "unbounded view is intended"
                    ),
                }
            )
    return advisories


def _advise_empirical_envelope(domain: DomainSpec, openness: OpennessSpec) -> list[dict[str, Any]]:
    """Warn that an empirically seeded field arrives wrapped, not bare.

    An ``empirical`` initialization stores the loaded asset as
    ``{origin, data_source, rows}``. ``value_type: object`` admits both that
    envelope and the bare table, so nothing tells an author that consumers must
    unwrap it. One process that read the envelope as if it were the table --
    iterating it to its own keys -- overwrote a study's follow graph with
    character lists in the first round, and it never recovered.
    """
    initialization = getattr(domain, "initialization", None)
    if initialization is None:
        return []
    raw = (
        initialization.model_dump(mode="json")
        if hasattr(initialization, "model_dump")
        else initialization
    )
    if not isinstance(raw, dict) or str(raw.get("mode", "")) != "empirical":
        return []
    field = str(raw.get("state_field", "population"))

    def effect_field(effect: Any) -> str:
        if isinstance(effect, Mapping):
            return str(effect.get("field", ""))
        return str(getattr(effect, "field", "") or "")

    writers = sorted(
        {
            str(process.id)
            for process in openness.processes
            for effect in (process.state_effects or ())
            if effect_field(effect) == field
        }
    )
    return [
        {
            "code": "EMPIRICAL_ENVELOPE",
            "severity": "warning",
            "path": f"domain.initialization/{field}",
            "message": (
                f"'{field}' is seeded empirically, so it holds "
                "{origin, data_source, rows} rather than the loaded table; every "
                "reader must unwrap it"
                + (f" (written by: {', '.join(writers)})" if writers else "")
            ),
        }
    ]


def _schema_catalog(source: Path) -> dict[str, Any]:
    """Parse every schema asset under ``schemas/`` into a JSON Schema catalog (AW-18)."""
    schema_dir = source / "schemas"
    if not schema_dir.is_dir():
        return {}
    catalog: dict[str, Any] = {}
    for path in sorted(schema_dir.glob("*")):
        if not path.is_file() or path.suffix not in {".yaml", ".yml", ".json"}:
            continue
        # The closure's exclusion rule applies here too: a credential-like file in
        # schemas/ must not be parsed into the build's schemas.json (H2).
        if _exclusion_reason(Path("schemas") / path.name) is not None:
            continue
        # Refused before the parse, as a canonical file is: the closure refuses
        # a link too, but only after this had followed it and read its target.
        refusal = symlink_refusal(source, Path("schemas") / path.name)
        if refusal is not None:
            raise ValueError(refusal)
        try:
            value = yaml.safe_load(path.read_text())
        except yaml.YAMLError as exc:
            raise ValueError(f"SCHEMA_INVALID: schema {path.name} is not valid YAML/JSON") from exc
        # Boolean schemas (true/false) are valid under the package dialect
        # and must be accepted here, matching the runtime catalog validator.
        if not isinstance(value, (dict, bool)):
            raise ValueError(
                f"SCHEMA_INVALID: schema {path.name} must be an object or boolean schema"
            )
        catalog[path.stem] = value
    return catalog


def _text_from_bytes(content: bytes) -> str:
    """The text ``Path.read_text`` would return, so a hash does not move with newlines."""
    return content.decode().replace("\r\n", "\n").replace("\r", "\n")


def _prompts_from_contents(contents: Mapping[str, bytes]) -> dict[str, str]:
    """Top-level prompt texts from the bytes the closure already hashed."""
    prompts: dict[str, str] = {}
    for path, content in contents.items():
        relative = Path(path)
        if (
            len(relative.parts) == 2
            and relative.parts[0] == "prompts"
            and relative.suffix == ".txt"
        ):
            prompts[relative.stem] = _text_from_bytes(content)
    return prompts


def _schemas_from_contents(contents: Mapping[str, bytes]) -> dict[str, Any]:
    """Schemas parsed from the closure's bytes, not a second read of the package."""
    catalog: dict[str, Any] = {}
    for path, content in sorted(contents.items()):
        relative = Path(path)
        if len(relative.parts) != 2 or relative.parts[0] != "schemas":
            continue
        if relative.suffix not in {".yaml", ".yml", ".json"}:
            continue
        try:
            value = yaml.safe_load(_text_from_bytes(content))
        except yaml.YAMLError as exc:
            raise ValueError(
                f"SCHEMA_INVALID: schema {relative.name} is not valid YAML/JSON"
            ) from exc
        if not isinstance(value, (dict, bool)):
            raise ValueError(
                f"SCHEMA_INVALID: schema {relative.name} must be an object or boolean schema"
            )
        catalog[relative.stem] = value
    return catalog


def _data_manifest_from_contents(contents: Mapping[str, bytes]) -> dict[str, str]:
    """Digests of the closure's data bytes, so the hash and the copy cannot diverge."""
    return {
        Path(path).relative_to("data").as_posix(): hashlib.sha256(content).hexdigest()
        for path, content in sorted(contents.items())
        if Path(path).parts[:1] == ("data",)
    }


def _code_manifest_from_contents(contents: Mapping[str, bytes]) -> dict[str, str]:
    """Digests of the closure's carried code bytes, keyed by package path.

    Path and byte digest together enter ``source_hash``: renaming a carried
    module changes the build identity as much as editing it, while a package
    that carries no code file yields an empty map and contributes no hash entry.
    """
    return {
        Path(path).as_posix(): hashlib.sha256(content).hexdigest()
        for path, content in sorted(contents.items())
        if Path(path).parts[:1] == ("code",)
    }


_DECLARATION_FILE = "code/declarations.yaml"
_DECLARATION_TOP_LEVEL_KEYS = frozenset({"schema_version", "study_id", "functions"})
_DECLARATION_ENTRY_KEYS = frozenset(
    {
        "id",
        "module",
        "function",
        "assumption",
        "evidence_refs",
        "parameters",
        "reads",
        "writes",
        "draws_random",
        "imports",
        "rationale",
    }
)
_DECLARATION_READ_KEYS = frozenset({"condition", "states", "artifacts"})
_DECLARATION_WRITE_KEYS = frozenset({"states", "artifacts"})
_DECLARATION_EVIDENCE_FORM = (
    "evidence_refs must be a list of non-empty strings citing the recorded turns that asked for it"
)
_DECLARATION_PARAMETER_FORM = (
    ". A parameter names a condition path (condition.*), a context item the context"
    " policy allows (context.data.*), a process input (inputs.*), phase or actor_ids,"
    " and never a setting in executor.parameters"
)


@dataclass(frozen=True)
class _Declaration:
    """One entry of ``code/declarations.yaml`` whose core fields are well typed.

    ``parameters``, ``reads`` and ``writes`` hold the names of a well-shaped
    field; a field the shape check refused is ``None`` so it is not checked
    again under an undeclared-name code.
    """

    declaration_id: str
    module: str
    function: str
    draws_random: bool
    assumption: str
    rationale: str
    evidence_refs: Any
    path: str
    has_evidence_refs: bool = False
    parameters: tuple[str, ...] | None = None
    reads: Mapping[str, tuple[str, ...]] | None = None
    writes: Mapping[str, tuple[str, ...]] | None = None


def _declaration_issue(
    code: str,
    path: str,
    message: str,
    related_ids: tuple[str, ...] = (),
) -> dict[str, Any]:
    return {
        "code": code,
        "path": path,
        "message": message,
        "related_ids": related_ids,
    }


def _declaration_string_list(
    value: Any, *, field: str, path: str, message: str | None = None
) -> dict[str, Any] | None:
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        return _declaration_issue(
            "DECLARATION_INVALID",
            path,
            message or f"{field} must be a list of strings",
        )
    return None


def _declaration_states_evidence(value: Any) -> bool:
    """Whether ``evidence_refs`` holds at least one non-blank string.

    An absent key, ``[]``, ``[""]``, ``["  "]`` and a value that is not a list of
    strings all state nothing. The refs are not resolved against a session's
    turns; any non-blank string states them.
    """
    return (
        isinstance(value, list)
        and all(isinstance(item, str) for item in value)
        and any(item.strip() for item in value)
    )


def _declaration_parameters(value: Any, *, path: str) -> dict[str, Any] | None:
    if not isinstance(value, list):
        return _declaration_issue(
            "DECLARATION_INVALID", path, "parameters must be a list of {name, type} pairs"
        )
    for item in value:
        if (
            not isinstance(item, Mapping)
            or set(item) != {"name", "type"}
            or not all(isinstance(item[key], str) for key in ("name", "type"))
        ):
            return _declaration_issue(
                "DECLARATION_INVALID",
                path,
                "parameters must be a list of {name, type} string pairs",
            )
    return None


def _declaration_path_map(
    value: Any, *, field: str, allowed: frozenset[str], path: str
) -> dict[str, Any] | None:
    if not isinstance(value, Mapping):
        return _declaration_issue(
            "DECLARATION_INVALID",
            path,
            f"{field} must be a mapping of string lists; it admits the keys "
            f"{', '.join(sorted(allowed))}",
        )
    for key, entries in value.items():
        if key not in allowed:
            return _declaration_issue(
                "DECLARATION_INVALID",
                f"{path}.{key}",
                f"{field} does not name the key {key!r}; it admits {sorted(allowed)}",
            )
        if not isinstance(entries, list) or not all(isinstance(item, str) for item in entries):
            return _declaration_issue(
                "DECLARATION_INVALID",
                f"{path}.{key}",
                f"{field}.{key} must be a list of strings; {field} admits the keys "
                f"{', '.join(sorted(allowed))}",
            )
    return None


def _condition_name_declared(name: str, condition_paths: set[str] | None) -> bool:
    """Whether a ``condition…`` name resolves in a declared condition.

    ``condition`` and ``condition.factors`` are always readable. A deeper path
    is readable when it equals or lies beneath a path the protocol's expanded
    conditions make readable, the rule ``CONDITION_FACTOR_UNKNOWN`` uses.
    ``None`` means the protocol could not be expanded, so no condition name is
    judged; ``PROTOCOL_CONDITIONS_AMBIGUOUS`` or ``CONDITION_ID_COLLISION``
    reports the package instead.
    """
    if name in {"condition", "condition.factors"}:
        return True
    if not name.startswith("condition."):
        return False
    if condition_paths is None:
        return True
    return any(name == known or name.startswith(f"{known}.") for known in condition_paths)


def _parameter_name_declared(
    name: str,
    *,
    condition_paths: set[str] | None,
    allowed_context: frozenset[str],
    input_ids: frozenset[str],
) -> bool:
    """Whether the package declares a ``parameters`` name, read by its root."""
    if name in {
        "phase",
        "actor_ids",
        "context.data",
        "inputs",
        "condition",
        "condition.factors",
    }:
        return True
    if name.startswith("condition."):
        return _condition_name_declared(name, condition_paths)
    if name.startswith("context.data."):
        path = name.removeprefix("context.data.")
        return any(path == allowed or path.startswith(f"{allowed}.") for allowed in allowed_context)
    if name.startswith("inputs."):
        return name.removeprefix("inputs.") in input_ids
    return False


def _read_name_declared(
    key: str,
    name: str,
    *,
    condition_paths: set[str] | None,
    states: frozenset[str],
    artifacts: frozenset[str],
) -> bool:
    """Whether the package declares a ``reads`` entry."""
    if key == "condition":
        return _condition_name_declared(name, condition_paths)
    if key == "states":
        return any(spelling in states for spelling in _state_spellings(name))
    if key == "artifacts":
        return name in artifacts
    return False


def _write_name_declared(
    key: str,
    name: str,
    *,
    states: frozenset[str],
    artifacts: frozenset[str],
) -> bool:
    """Whether the package declares a ``writes`` entry."""
    if key == "states":
        return any(spelling in states for spelling in _state_spellings(name))
    if key == "artifacts":
        return name in artifacts
    return False


def _undeclared_declaration_issue(
    code: str,
    declaration: _Declaration,
    field: str,
    name: str,
    verb: str,
) -> dict[str, Any]:
    """One issue naming the declaration and the package-undeclared name."""
    message = (
        f"declaration '{declaration.declaration_id}' {verb} '{name}', "
        "which the package does not declare"
    )
    if field == "parameters":
        message += _DECLARATION_PARAMETER_FORM
    return _declaration_issue(
        code,
        f"{declaration.path}/{field}",
        message,
        (declaration.declaration_id, name),
    )


def _unadmitted_declaration_issue(
    code: str,
    declaration: _Declaration,
    field: str,
    name: str,
    process_id: str,
    reason: str,
) -> dict[str, Any]:
    """One issue naming the declaration, the package-declared name and the process.

    The message says what the binding process lacks, which is how it differs
    from the package-level issue above.
    """
    return _declaration_issue(
        code,
        f"{declaration.path}/{field}",
        f"declaration '{declaration.declaration_id}' names '{name}', which "
        f"process '{process_id}' does not admit: {reason}",
        (declaration.declaration_id, name, process_id),
    )


def _effective_context_allows(process: Any, policies: Mapping[str, Any]) -> tuple[str, ...]:
    """The allow entries ``ContextEngine.build`` does not always skip for a process.

    A built-in or unknown policy is not in ``policies`` and allows nothing. An
    entry under ``available_when`` still admits: the gate is by time, not always.
    """
    definition = policies.get(str(process.context_policy))
    if not isinstance(definition, Mapping):
        return ()
    redact = {str(item) for item in definition.get("redact") or ()}
    return tuple(str(item) for item in definition.get("allow") or () if str(item) not in redact)


def _path_equals_or_beneath(name: str, entries: tuple[str, ...]) -> bool:
    """Whether ``name`` equals an entry or lies beneath it, by literal spelling."""
    return any(name == entry or name.startswith(f"{entry}.") for entry in entries)


def _reads_condition_entries(value: Any) -> tuple[str, ...]:
    """The strings a process's ``reads_condition`` names, or none when malformed."""
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        return ()
    return tuple(value)


def _parameter_admission_refusal(
    name: str,
    *,
    declaration: _Declaration,
    process: Any,
    allows: tuple[str, ...],
) -> str | None:
    """Why a binding process does not admit a package-declared ``parameters`` name."""
    if name in {"phase", "actor_ids", "context.data", "inputs"}:
        return None
    if name == "condition" or name.startswith("condition."):
        entries = (declaration.reads or {}).get("condition", ()) + _reads_condition_entries(
            process.executor.parameters.get("reads_condition")
        )
        if _path_equals_or_beneath(name, entries):
            return None
        return "its reads_condition does not cover it"
    if name.startswith("context.data."):
        path = name.removeprefix("context.data.")
        if _path_equals_or_beneath(path, allows):
            return None
        return "its context policy does not allow it"
    if name.startswith("inputs."):
        taken = {str(item) for item in process.inputs}
        return None if name.removeprefix("inputs.") in taken else "its inputs do not include it"
    return "its inputs do not include it"


def _read_admission_refusal(
    key: str,
    name: str,
    *,
    process: Any,
    allows: tuple[str, ...],
) -> str | None:
    """Why a binding process does not admit a package-declared ``reads`` entry."""
    if key == "condition":
        # The entry is itself the naming T4 asks for; the package level checked it.
        return None
    if key == "states":
        spellings = _state_spellings(name)
        admitted = any(
            allow == "state"
            or any(allow == spelling or allow.startswith(f"{spelling}.") for spelling in spellings)
            for allow in allows
        )
        return None if admitted else "its context policy does not allow it"
    if key == "artifacts":
        if name not in {str(item) for item in process.inputs}:
            return "its inputs do not include it"
        admitted = any(allow == "inputs" or allow.startswith("inputs.") for allow in allows)
        return None if admitted else "its context policy does not allow inputs"
    return "its context policy does not allow it"


def _write_admission_refusal(key: str, name: str, *, process: Any) -> str | None:
    """Why a binding process does not admit a package-declared ``writes`` entry."""
    if key == "states":
        spellings = set(_state_spellings(name))
        fields = {
            str(effect.get("field"))
            for effect in process.state_effects
            if isinstance(effect, Mapping) and effect.get("field") is not None
        }
        return None if fields & spellings else "its state_effects do not name it"
    if key == "artifacts":
        outputs = {str(output.artifact_type) for output in process.outputs}
        return None if name in outputs else "its outputs do not include it"
    return "its outputs do not include it"


def _module_scope_bindings(tree: ast.Module) -> set[str]:
    """Names bound at a module's top level, without executing or importing it.

    Module scope is the module's top level and the bodies of module-level
    ``if``, ``try`` and ``with`` statements, not function or class bodies. A
    name is bound by ``def``, ``async def``, ``class``, a plain-name assignment,
    a walrus, or an import alias; ``from x import *`` binds no name compile can
    see.
    """
    names: set[str] = set()

    def bind_target(target: ast.AST) -> None:
        if isinstance(target, ast.Name):
            names.add(target.id)

    def bind_walrus(expression: ast.AST) -> None:
        for node in ast.walk(expression):
            if isinstance(node, ast.NamedExpr) and isinstance(node.target, ast.Name):
                names.add(node.target.id)

    def visit_block(statements: list[ast.stmt]) -> None:
        for statement in statements:
            visit_statement(statement)

    def visit_statement(statement: ast.stmt) -> None:
        if isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(statement.name)
            return
        if isinstance(statement, ast.Assign):
            for target in statement.targets:
                bind_target(target)
            bind_walrus(statement.value)
            return
        if isinstance(statement, ast.AnnAssign):
            if statement.value is not None:
                bind_target(statement.target)
                bind_walrus(statement.value)
            return
        if isinstance(statement, ast.Import):
            for alias in statement.names:
                names.add(alias.asname or alias.name.split(".")[0])
            return
        if isinstance(statement, ast.ImportFrom):
            for alias in statement.names:
                if alias.name != "*":
                    names.add(alias.asname or alias.name)
            return
        if isinstance(statement, ast.If):
            bind_walrus(statement.test)
            visit_block(statement.body)
            visit_block(statement.orelse)
            return
        if isinstance(statement, (ast.Try, ast.TryStar)):
            visit_block(statement.body)
            visit_block(statement.orelse)
            visit_block(statement.finalbody)
            for handler in statement.handlers:
                visit_block(handler.body)
            return
        if isinstance(statement, (ast.With, ast.AsyncWith)):
            for item in statement.items:
                bind_walrus(item.context_expr)
                if item.optional_vars is not None:
                    bind_target(item.optional_vars)
            visit_block(statement.body)
            return
        for child in ast.iter_child_nodes(statement):
            if isinstance(child, ast.expr):
                bind_walrus(child)

    visit_block(tree.body)
    return names


def _declaration_code_exists(
    declaration: _Declaration,
    contents: Mapping[str, bytes],
    parsed: dict[str, set[str] | None],
) -> str | None:
    """Why the declaration names code the package does not bind, or ``None``."""
    path = f"code/{declaration.module}.py"
    if path not in contents:
        return (
            f"declaration '{declaration.declaration_id}' names "
            f"'{declaration.module}.{declaration.function}', but the package carries "
            f"no {path}"
        )
    if declaration.module not in parsed:
        try:
            tree = ast.parse(contents[path])
        except (SyntaxError, ValueError):
            parsed[declaration.module] = None
        else:
            parsed[declaration.module] = _module_scope_bindings(tree)
    bindings = parsed[declaration.module]
    if bindings is None:
        return (
            f"declaration '{declaration.declaration_id}' names "
            f"'{declaration.module}.{declaration.function}', but {path} does not parse"
        )
    if declaration.function not in bindings:
        return (
            f"declaration '{declaration.declaration_id}' names "
            f"'{declaration.module}.{declaration.function}', which {path} does not bind "
            "at module scope"
        )
    return None


def _parse_declaration_entries(
    contents: Mapping[str, bytes],
    *,
    package_study_id: str | None,
) -> tuple[list[dict[str, Any]], list[_Declaration], bool]:
    """Read and shape-check ``code/declarations.yaml``, returning its entries.

    Shape faults are reported with ``DECLARATION_INVALID`` in the same order and
    wording ``_validate_declarations`` has always used. The third item says
    whether the document's shape allowed its entries to be validated further;
    it is false when the file is absent, does not parse, is not a mapping or
    has no ``functions`` list. ``package_study_id`` compares ``study_id`` when
    known; ``None`` checks only that ``study_id`` is a string, so a declaration
    can still be shape-checked when the rest of the package cannot load.
    """
    raw = contents.get(_DECLARATION_FILE)
    if raw is None:
        return [], [], False
    path = _DECLARATION_FILE
    try:
        document = yaml.safe_load(_text_from_bytes(raw))
    except (UnicodeDecodeError, yaml.YAMLError) as exc:
        return (
            [_declaration_issue("DECLARATION_INVALID", path, f"{path} is not valid YAML: {exc}")],
            [],
            False,
        )
    if not isinstance(document, Mapping):
        return (
            [
                _declaration_issue(
                    "DECLARATION_INVALID",
                    path,
                    f"{path} must be a mapping with schema_version, study_id and functions",
                )
            ],
            [],
            False,
        )

    errors: list[dict[str, Any]] = []

    def invalid(json_path: str, message: str) -> None:
        errors.append(_declaration_issue("DECLARATION_INVALID", json_path, message))

    for key in document:
        if key not in _DECLARATION_TOP_LEVEL_KEYS:
            invalid(path, f"{path} has the unknown top-level key {key!r}")

    schema_version = document.get("schema_version")
    if not isinstance(schema_version, str) or schema_version != "1.0":
        invalid(f"{path}/schema_version", 'schema_version must be the string "1.0"')

    study_id = document.get("study_id")
    if not isinstance(study_id, str):
        invalid(f"{path}/study_id", "study_id must be the package's study_id string")
    elif package_study_id is not None and study_id != package_study_id:
        invalid(
            f"{path}/study_id",
            f"study_id {study_id!r} differs from the package's study_id {package_study_id!r}",
        )

    functions = document.get("functions")
    if not isinstance(functions, list):
        invalid(f"{path}/functions", "functions must be a list of declarations")
        return errors, [], False

    declarations: list[_Declaration] = []
    for index, entry in enumerate(functions):
        entry_path = f"{path}/functions[{index}]"
        if not isinstance(entry, Mapping):
            invalid(entry_path, f"{entry_path} must be a mapping")
            continue
        for key in entry:
            if key not in _DECLARATION_ENTRY_KEYS:
                invalid(entry_path, f"declaration {index} has the unknown key {key!r}")
        for required in ("id", "module", "function", "draws_random"):
            if required not in entry:
                invalid(entry_path, f"declaration {index} lacks {required}")
        for field in ("id", "module", "function", "assumption", "rationale"):
            if field in entry and not isinstance(entry[field], str):
                invalid(entry_path, f"declaration {index} field {field} must be a string")
        if "draws_random" in entry and not isinstance(entry["draws_random"], bool):
            invalid(entry_path, f"declaration {index} field draws_random must be a boolean")
        if "module" in entry and isinstance(entry["module"], str):
            module = entry["module"]
            if not module.isidentifier():
                invalid(
                    entry_path,
                    f"declaration module {module!r} is not a single Python identifier",
                )
        declaration_id = entry.get("id")
        if isinstance(declaration_id, str) and not re.fullmatch(STABLE_ID_PATTERN, declaration_id):
            invalid(
                entry_path,
                f"declaration id {declaration_id!r} is not a stable identifier",
            )
        parameters: tuple[str, ...] | None = None
        if "parameters" in entry:
            issue = _declaration_parameters(entry["parameters"], path=f"{entry_path}/parameters")
            if issue is not None:
                errors.append(issue)
            else:
                parameters = tuple(str(item["name"]) for item in entry["parameters"])
        reads: Mapping[str, tuple[str, ...]] | None = None
        writes: Mapping[str, tuple[str, ...]] | None = None
        for field, allowed in (
            ("reads", _DECLARATION_READ_KEYS),
            ("writes", _DECLARATION_WRITE_KEYS),
        ):
            if field in entry:
                issue = _declaration_path_map(
                    entry[field], field=field, allowed=allowed, path=f"{entry_path}/{field}"
                )
                if issue is not None:
                    errors.append(issue)
                    continue
                paths = {
                    str(key): tuple(str(item) for item in values)
                    for key, values in entry[field].items()
                }
                if field == "reads":
                    reads = paths
                else:
                    writes = paths
        for field in ("imports", "evidence_refs"):
            if field in entry:
                issue = _declaration_string_list(
                    entry[field],
                    field=field,
                    path=f"{entry_path}/{field}",
                    message=_DECLARATION_EVIDENCE_FORM if field == "evidence_refs" else None,
                )
                if issue is not None:
                    errors.append(issue)
        if (
            isinstance(declaration_id, str)
            and isinstance(entry.get("module"), str)
            and isinstance(entry.get("function"), str)
            and isinstance(entry.get("draws_random"), bool)
        ):
            declarations.append(
                _Declaration(
                    declaration_id=declaration_id,
                    module=entry["module"],
                    function=entry["function"],
                    draws_random=entry["draws_random"],
                    assumption=(
                        entry["assumption"] if isinstance(entry.get("assumption"), str) else ""
                    ),
                    rationale=(
                        entry["rationale"] if isinstance(entry.get("rationale"), str) else ""
                    ),
                    evidence_refs=entry.get("evidence_refs"),
                    path=entry_path,
                    has_evidence_refs="evidence_refs" in entry,
                    parameters=parameters,
                    reads=reads,
                    writes=writes,
                )
            )
    return errors, declarations, True


def _validate_declarations(
    loaded: Mapping[str, Any],
    contents: Mapping[str, bytes],
    package_provenance: Mapping[str, Any] | None,
) -> list[dict[str, Any]]:
    """Check ``code/declarations.yaml`` as data, without loading package code.

    Data is read from the bytes the closure pins. Shape faults are reported
    first; the remaining checks follow T4's order: duplicate ids and code
    bindings, code existence by ``ast``, the package-level names of
    ``parameters``, ``reads`` and ``writes``, ``draws_random`` against the bound
    process's mode, then the assumption, rationale and -- when the caller's
    ``package_provenance`` record has ``origin`` exactly ``"elicitation"`` --
    ``evidence_refs`` a bound declaration must state. Every fault is reported
    rather than the first, so one declaration's faults hide no other's.
    """
    if contents.get(_DECLARATION_FILE) is None:
        return []
    path = _DECLARATION_FILE
    package_study_id = str(getattr(loaded["study"], "study_id", ""))
    errors, declarations, complete = _parse_declaration_entries(
        contents, package_study_id=package_study_id
    )
    if not complete:
        return errors

    by_id: dict[str, list[_Declaration]] = {}
    by_code: dict[tuple[str, str], list[_Declaration]] = {}
    for declaration in declarations:
        by_id.setdefault(declaration.declaration_id, []).append(declaration)
        by_code.setdefault((declaration.module, declaration.function), []).append(declaration)
    for declaration_id, group in by_id.items():
        if len(group) > 1:
            errors.append(
                _declaration_issue(
                    "DECLARATION_DUPLICATE",
                    f"{path}/functions",
                    f"declaration id {declaration_id!r} is declared {len(group)} times",
                    (declaration_id,),
                )
            )
    for (module, function), group in by_code.items():
        if len(group) > 1:
            ids = tuple(declaration.declaration_id for declaration in group)
            errors.append(
                _declaration_issue(
                    "DECLARATION_DUPLICATE",
                    f"{path}/functions",
                    f"declarations {', '.join(ids)} all name '{module}.{function}'",
                    ids,
                )
            )

    bindings: dict[tuple[str, str], list[tuple[str, str]]] = {}
    processes_by_id = {str(process.id): process for process in loaded["openness"].processes}
    for process in loaded["openness"].processes:
        mode = str(process.executor.mode)
        if mode not in {"computational", "stochastic"}:
            continue
        key = "function" if mode == "stochastic" else "entry_point"
        reference = str(process.executor.parameters.get(key, "") or "")
        parts = reference.split(":")
        if len(parts) == 3 and parts[0] == "package" and parts[1] and parts[2]:
            bindings.setdefault((parts[1], parts[2]), []).append((str(process.id), mode))

    parsed: dict[str, set[str] | None] = {}
    for declaration in declarations:
        message = _declaration_code_exists(declaration, contents, parsed)
        if message is not None:
            errors.append(
                _declaration_issue(
                    "DECLARATION_NO_CODE",
                    f"{path}/functions",
                    message,
                    (declaration.declaration_id,),
                )
            )
    domain = loaded["domain"]
    states = frozenset(str(state.id) for state in domain.states)
    artifacts = frozenset(str(artifact.id) for artifact in domain.artifacts)
    input_ids = artifacts | frozenset(str(process.id) for process in loaded["openness"].processes)
    allowed_context = frozenset(
        str(allowed)
        for policy in _resolve_context_policies(domain)
        for allowed in (policy.get("allow") or ())
    )
    resolved_policies = {
        str(policy.get("id")): policy for policy in _resolve_context_policies(domain)
    }
    effective_allows = {
        process_id: _effective_context_allows(process, resolved_policies)
        for process_id, process in processes_by_id.items()
    }
    try:
        condition_paths: set[str] | None = _resolvable_condition_paths(
            loaded["protocol"].model_dump(mode="json")
        )
    except ValueError:
        # The package itself is refused for the unreadable protocol; guessing
        # which condition names it would resolve is not these checks' business.
        condition_paths = None
    # A name repeated in one field is one fault: judge each name once.
    for declaration in declarations:
        binding_processes = bindings.get((declaration.module, declaration.function), [])
        for name in dict.fromkeys(declaration.parameters or ()):
            if not _parameter_name_declared(
                name,
                condition_paths=condition_paths,
                allowed_context=allowed_context,
                input_ids=input_ids,
            ):
                errors.append(
                    _undeclared_declaration_issue(
                        "DECLARATION_PARAMETER_UNDECLARED",
                        declaration,
                        "parameters",
                        name,
                        "names parameter",
                    )
                )
                continue
            for process_id, _mode in binding_processes:
                process = processes_by_id[process_id]
                reason = _parameter_admission_refusal(
                    name,
                    declaration=declaration,
                    process=process,
                    allows=effective_allows[process_id],
                )
                if reason is not None:
                    errors.append(
                        _unadmitted_declaration_issue(
                            "DECLARATION_PARAMETER_UNDECLARED",
                            declaration,
                            "parameters",
                            name,
                            process_id,
                            reason,
                        )
                    )
    for declaration in declarations:
        binding_processes = bindings.get((declaration.module, declaration.function), [])
        for key in ("condition", "states", "artifacts"):
            for name in dict.fromkeys((declaration.reads or {}).get(key, ())):
                if not _read_name_declared(
                    key,
                    name,
                    condition_paths=condition_paths,
                    states=states,
                    artifacts=artifacts,
                ):
                    errors.append(
                        _undeclared_declaration_issue(
                            "DECLARATION_READ_UNDECLARED",
                            declaration,
                            f"reads/{key}",
                            name,
                            "reads",
                        )
                    )
                    continue
                for process_id, _mode in binding_processes:
                    process = processes_by_id[process_id]
                    reason = _read_admission_refusal(
                        key,
                        name,
                        process=process,
                        allows=effective_allows[process_id],
                    )
                    if reason is not None:
                        errors.append(
                            _unadmitted_declaration_issue(
                                "DECLARATION_READ_UNDECLARED",
                                declaration,
                                f"reads/{key}",
                                name,
                                process_id,
                                reason,
                            )
                        )
    for declaration in declarations:
        binding_processes = bindings.get((declaration.module, declaration.function), [])
        for key in ("states", "artifacts"):
            for name in dict.fromkeys((declaration.writes or {}).get(key, ())):
                if not _write_name_declared(
                    key,
                    name,
                    states=states,
                    artifacts=artifacts,
                ):
                    errors.append(
                        _undeclared_declaration_issue(
                            "DECLARATION_WRITE_UNDECLARED",
                            declaration,
                            f"writes/{key}",
                            name,
                            "writes",
                        )
                    )
                    continue
                for process_id, _mode in binding_processes:
                    process = processes_by_id[process_id]
                    reason = _write_admission_refusal(key, name, process=process)
                    if reason is not None:
                        errors.append(
                            _unadmitted_declaration_issue(
                                "DECLARATION_WRITE_UNDECLARED",
                                declaration,
                                f"writes/{key}",
                                name,
                                process_id,
                                reason,
                            )
                        )
    for declaration in declarations:
        for process_id, mode in bindings.get((declaration.module, declaration.function), []):
            expected = mode == "stochastic"
            if declaration.draws_random != expected:
                errors.append(
                    _declaration_issue(
                        "DECLARATION_RANDOM_MODE",
                        f"{path}/functions",
                        f"process '{process_id}' is {mode}, so declaration "
                        f"'{declaration.declaration_id}' must have draws_random "
                        f"{str(expected).lower()}, not "
                        f"{str(declaration.draws_random).lower()}",
                        (declaration.declaration_id, process_id),
                    )
                )
    requires_evidence = (
        isinstance(package_provenance, Mapping)
        and package_provenance.get("origin") == "elicitation"
    )
    for declaration in declarations:
        if not bindings.get((declaration.module, declaration.function)):
            continue
        for field, value in (
            ("assumption", declaration.assumption),
            ("rationale", declaration.rationale),
        ):
            if not value.strip():
                errors.append(
                    _declaration_issue(
                        "DECLARATION_UNSTATED",
                        f"{path}/functions",
                        f"declaration '{declaration.declaration_id}' is bound as an "
                        f"executor but states no {field}",
                        (declaration.declaration_id,),
                    )
                )
        if requires_evidence and not _declaration_states_evidence(declaration.evidence_refs):
            if declaration.has_evidence_refs:
                message = (
                    f"declaration '{declaration.declaration_id}' is bound as an executor "
                    f"but its evidence_refs states no recorded turn; "
                    f"{_DECLARATION_EVIDENCE_FORM}"
                )
            else:
                message = (
                    f"declaration '{declaration.declaration_id}' is bound as an "
                    f"executor but states no evidence_refs"
                )
            errors.append(
                _declaration_issue(
                    "DECLARATION_UNSTATED",
                    f"{path}/functions",
                    message,
                    (declaration.declaration_id,),
                )
            )
    return errors


def _declared_package_bindings(contents: Mapping[str, bytes]) -> set[tuple[str, str]]:
    """The ``(module, function)`` pairs ``code/declarations.yaml`` names.

    Read as data from the closure's bytes, exactly as ``_validate_declarations``
    reads it: whenever the file parses as a mapping whose ``functions`` is a
    list, every entry that has a string ``module`` and ``function`` binds that
    pair, whatever else in the file is refused. A file that is absent, does not
    parse or has no such list binds nothing.
    """
    raw = contents.get(_DECLARATION_FILE)
    if raw is None:
        return set()
    try:
        document = yaml.safe_load(_text_from_bytes(raw))
    except (UnicodeDecodeError, yaml.YAMLError):
        return set()
    if not isinstance(document, Mapping):
        return set()
    functions = document.get("functions")
    if not isinstance(functions, list):
        return set()
    bindings: set[tuple[str, str]] = set()
    for entry in functions:
        if not isinstance(entry, Mapping):
            continue
        module = entry.get("module")
        function = entry.get("function")
        if isinstance(module, str) and isinstance(function, str):
            bindings.add((module, function))
    return bindings


def _undeclared_package_code_issues(
    loaded: Mapping[str, Any],
    contents: Mapping[str, bytes],
    package_provenance: Mapping[str, Any] | None,
) -> list[dict[str, Any]]:
    """Refuse an undeclared ``package:`` reference unless the record says imported.

    ``package_provenance`` is the caller's record, trusted as given. Only a
    mapping whose ``origin`` is exactly ``"imported"`` admits undeclared package
    code; nothing is read from the package directory. A reference is bound when
    an entry of ``functions`` names its two parts, character for character --
    even when ``_validate_declarations`` refuses that entry, which then reports
    the fault with its own code and no issue here.
    """
    if isinstance(package_provenance, Mapping) and package_provenance.get("origin") == "imported":
        return []
    bindings = _declared_package_bindings(contents)
    issues: list[dict[str, Any]] = []
    for process in loaded["openness"].processes:
        mode = str(process.executor.mode)
        if mode not in {"computational", "stochastic"}:
            continue
        key = "function" if mode == "stochastic" else "entry_point"
        reference = str(process.executor.parameters.get(key, "") or "")
        parts = reference.split(":")
        if len(parts) != 3 or parts[0] != "package":
            continue
        if (parts[1], parts[2]) in bindings:
            continue
        issues.append(
            _declaration_issue(
                "PACKAGE_CODE_UNDECLARED",
                _DECLARATION_FILE,
                f"process '{process.id}' runs the package reference '{reference}', which no "
                f"declaration in {_DECLARATION_FILE} binds; undeclared package code compiles "
                "only from a specification recorded as imported",
                (str(process.id), reference),
            )
        )
    return issues


def _data_manifest(source: Path) -> dict[str, str]:
    """sha256 digests of every empirical data asset under ``data/`` (AW-06).

    Judged by the closure's own rules, so this manifest and the build's embedded
    data agree: a symlinked asset is not carried (the closure refuses links), and
    neither is a file the closure's own exclusion drops.
    """
    data_dir = source / "data"
    if not data_dir.is_dir():
        return {}
    return {
        path.relative_to(data_dir).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(data_dir.rglob("*"))
        if path.is_file()
        if symlink_refusal(source, Path("data") / path.relative_to(data_dir)) is None
        if _exclusion_reason(Path("data") / path.relative_to(data_dir)) is None
    }


def read_declared_theory_inputs(loaded: Mapping[str, Any]) -> tuple[dict[str, list[str]], set[str]]:
    """Read the openness edges and domain mechanism ids a package declares.

    The result is exactly what ``StudyCompiler._compile_theory_execution``
    treats as declared: a theory precedence on an edge here is refused, and a
    ``mechanism_binding`` must name one of these ids. One reader keeps the
    compile check and the theory requests in agreement.

    ``dependencies`` is read as an ``after`` list when it is a mapping, or as
    the value itself when it is a list; any other shape declares no edge, as
    compile has always read it.
    """
    dependencies: dict[str, list[str]] = {}
    openness = loaded.get("openness")
    for process in getattr(openness, "processes", ()):
        declared = process.dependencies
        after = declared.get("after", []) if isinstance(declared, Mapping) else declared
        if isinstance(after, list):
            dependencies[str(process.id)] = [str(dependency) for dependency in after]
    domain = loaded.get("domain")
    mechanisms: set[str] = {
        mechanism.id for mechanism in getattr(domain, "mechanisms", ()) if hasattr(mechanism, "id")
    }
    return dependencies, mechanisms


class StudyCompiler:
    compiler_version = "1.0"

    def __init__(
        self,
        source: str | Path,
        *,
        theory_templates: Mapping[str, Mapping[str, Any]] | None = None,
        stored: bool = False,
        package_provenance: Mapping[str, Any] | None = None,
    ):
        self.source = Path(source)
        # The caller's record of how the package was obtained, trusted as given.
        # Compile never reads it from the source directory; the import gate is
        # its only reader, and nothing about it enters the build or its hashes.
        self.package_provenance = package_provenance
        # A specification the service stored may carry the defaults it once wrote;
        # its metadata.json says the service stored it, whichever way it is named.
        self.stored = stored or (self.source / "metadata.json").is_file()
        self.theory_templates = {
            str(key): dict(value) for key, value in (theory_templates or {}).items()
        }
        # Unread keys found by _load; compile reports them with the other issues.
        self._unread: list[dict[str, str]] = []

    def _strip_unread(self, name: str, document: dict[str, Any]) -> dict[str, Any]:
        """Remove keys nothing reads, recording each so compile can refuse it."""
        if self.stored:
            document = drop_legacy_defaults(name, document)
        for key, why in UNREAD_KEYS.get(name, {}).items():
            if key in document:
                del document[key]
                self._unread.append(
                    {"code": "PROTOCOL_KEY_UNREAD", "path": f"/{name}/{key}", "message": why}
                )
        delays = document.get("delays")
        if name == "theory" and isinstance(delays, list):
            for index, delay in enumerate(delays):
                if isinstance(delay, Mapping) and "rounds" in delay:
                    delays[index] = {k: v for k, v in delay.items() if k != "rounds"}
                    self._unread.append(
                        {
                            "code": "THEORY_DELAY_ROUNDS_UNREAD",
                            "path": f"/theory/delays/{index}/rounds",
                            "message": THEORY_DELAY_ROUNDS_MESSAGE,
                        }
                    )
        return document

    def _load(self) -> dict[str, Any]:
        self._unread = []
        loaded: dict[str, Any] = {}
        errors: list[str] = []
        for name, model in CANONICAL.items():
            path = self.source / f"{name}.yaml"
            # Refused before the parse. A link was followed, and a parse error
            # then echoed the target's contents.
            refusal = symlink_refusal(self.source, Path(f"{name}.yaml"))
            if refusal is not None:
                errors.append(refusal)
                continue
            if not path.is_file():
                errors.append(f"MISSING_ARTIFACT: {path.name}")
                continue
            try:
                document = yaml.safe_load(path.read_text()) or {}
            except yaml.YAMLError as exc:
                errors.append(f"SCHEMA_INVALID:{name}: {exc}")
                continue
            retired = RETIRED_KEYS.get(name, {})
            if isinstance(document, Mapping) and retired:
                found = sorted(set(document) & set(retired))
                for key in found:
                    errors.append(f"SPEC_KEY_RETIRED:{name}.{key}: {retired[key]}")
                if found:
                    # Validate without them, so the retirement is the only thing
                    # reported rather than being buried under "extra inputs are
                    # not permitted" for the same key.
                    document = {k: v for k, v in document.items() if k not in found}
            if isinstance(document, Mapping):
                document = self._strip_unread(name, dict(document))
            try:
                loaded[name] = model.model_validate(document)
            except ValidationError as exc:
                errors.append(f"SCHEMA_INVALID:{name}: {exc}")
        if errors:
            raise ValueError("\n".join(errors))
        study_ids = {item.study_id for item in loaded.values()}
        if len(study_ids) != 1:
            raise ValueError("STUDY_ID_MISMATCH: canonical artifacts must share study_id")
        return loaded

    @staticmethod
    def _ids(items: list[Any]) -> set[str]:
        return {item.id for item in items if hasattr(item, "id")}

    def _validate(self, loaded: dict[str, Any]) -> list[dict[str, str]]:
        openness = loaded["openness"]
        domain = loaded["domain"]
        policies = {"private", "public", "none"}
        for policy in domain.visibility:
            policy_id = (
                policy.get("id") if isinstance(policy, dict) else getattr(policy, "id", None)
            )
            if policy_id:
                policies.add(str(policy_id))
        errors: list[dict[str, str]] = []
        process_ids = self._ids(openness.processes)
        model_ids = self._ids(loaded["models"].models)
        artifact_ids = self._ids(domain.artifacts)
        seen: set[str] = set()
        catalogs = (
            ("models", loaded["models"].models),
            ("artifacts", domain.artifacts),
            ("attributes", domain.attributes),
            ("outcomes", loaded["outcomes"].outcomes),
            # Datasets are keyed by id when they materialise, so a second
            # declaration silently replaced the first and every outcome reading
            # that id was computed over the other declaration's rows.
            ("datasets", getattr(loaded["outcomes"], "datasets", None) or []),
        )
        for label, items in catalogs:
            ids = [item.id for item in items]
            if len(ids) != len(set(ids)):
                errors.append(
                    {
                        "code": "DUPLICATE_ID",
                        "path": f"/{label}",
                        "message": f"duplicate ID in {label}",
                    }
                )
        protocol = loaded["protocol"]
        if protocol.factors and protocol.conditions:
            # expand_protocol_conditions refuses this at run time, so a package
            # that compiled cleanly could only fail once a run was attempted.
            errors.append(
                {
                    "code": "PROTOCOL_CONDITIONS_AMBIGUOUS",
                    "path": "/protocol",
                    "message": (
                        "protocol declares both factors and explicit conditions; "
                        "declare one or the other"
                    ),
                }
            )
        from .runtime import ACTIVATION_ORDER_STREAM

        matching = protocol.matching
        for key in sorted(set(matching) - MATCHING_KEYS):
            errors.append(
                {
                    "code": "MATCHING_KEY_UNKNOWN",
                    "path": f"/protocol/matching/{key}",
                    "message": (
                        f"matching declares '{key}', which the engine never reads; it reads "
                        "only enabled and shared_streams (`genesis drop-unread` removes it)"
                    ),
                }
            )
        streams = {str(s.get("id")) for s in protocol.random_streams if isinstance(s, dict)} | {
            "conventional",
            ACTIVATION_ORDER_STREAM,
        }
        # The runtime matches on an executor's own random_stream id too.
        for process in loaded["openness"].processes:
            named = (getattr(process.executor, "parameters", None) or {}).get("random_stream")
            if named:
                streams.add(str(named))
        shared = matching.get("shared_streams")
        for stream in shared if isinstance(shared, list) else []:
            if str(stream) not in streams:
                errors.append(
                    {
                        "code": "MATCHING_STREAM_UNKNOWN",
                        "path": "/protocol/matching/shared_streams",
                        "message": (
                            f"shared stream '{stream}' is neither a declared random stream "
                            f"nor an engine stream ({', '.join(sorted(streams))}), so it "
                            "matches nothing"
                        ),
                    }
                )
        graph: dict[str, set[str]] = {p: set() for p in process_ids}
        for process in openness.processes:
            if process.id in seen:
                errors.append(
                    {
                        "code": "DUPLICATE_ID",
                        "path": f"openness.processes.{process.id}",
                        "message": f"duplicate process id '{process.id}'",
                    }
                )
            seen.add(process.id)
            if process.context_policy not in policies:
                errors.append(
                    {
                        "code": "REF_CONTEXT_POLICY",
                        "dependency_section": "domain",
                        "path": f"openness.processes.{process.id}.context_policy",
                        "message": f"unknown context policy '{process.context_policy}'",
                    }
                )
            if process.executor.model_profile and process.executor.model_profile not in model_ids:
                errors.append(
                    {
                        "code": "REF_MODEL_PROFILE",
                        "dependency_section": "models",
                        "path": f"openness.processes.{process.id}.executor.model_profile",
                        "message": f"unknown model profile '{process.executor.model_profile}'",
                    }
                )
            if process.prompt_ref and not self._prompt_exists(process.prompt_ref):
                variants = self._prompt_variants(process.prompt_ref)
                message = (
                    f"prompt '{process.prompt_ref}' must be prompts/{process.prompt_ref}.txt: "
                    f"prompts are plain-text templates (found {', '.join(variants)})"
                    if variants
                    else f"prompt '{process.prompt_ref}' is not present in prompts/"
                )
                errors.append(
                    {
                        "code": "REF_PROMPT",
                        "path": f"openness.processes.{process.id}.prompt_ref",
                        "message": message,
                    }
                )
            for output in process.outputs:
                if output.schema_ref not in artifact_ids and not self._schema_exists(
                    output.schema_ref
                ):
                    errors.append(
                        {
                            "code": "REF_SCHEMA",
                            "dependency_section": "schemas",
                            "path": f"openness.processes.{process.id}.outputs",
                            "message": (
                                f"unknown output schema '{output.schema_ref}'"
                                + self._schema_excluded_because(output.schema_ref)
                            ),
                        }
                    )
            for input_ref in process.inputs:
                if input_ref not in artifact_ids and input_ref not in process_ids:
                    errors.append(
                        {
                            "code": "REF_INPUT",
                            "dependency_section": "domain",
                            "path": f"openness.processes.{process.id}.inputs",
                            "message": f"unknown input '{input_ref}'",
                        }
                    )
            dependencies = (
                process.dependencies.get("after", [])
                if isinstance(process.dependencies, dict)
                else []
            )
            if not isinstance(dependencies, list) or any(
                not isinstance(dep, str) for dep in dependencies
            ):
                errors.append(
                    {
                        "code": "DEPENDENCIES_INVALID",
                        "path": f"/processes/{process.id}/dependencies/after",
                        "message": "dependencies.after must be a list of process IDs",
                    }
                )
                dependencies = []
            delay = (
                process.dependencies.get("delay")
                if isinstance(process.dependencies, dict)
                else None
            )
            if delay is not None:

                def _positive_rounds(value: Any) -> bool:
                    return (
                        isinstance(value, int | float)
                        and not isinstance(value, bool)
                        and math.isfinite(value)
                        and value > 0
                    )

                rounds = delay.get("rounds") if isinstance(delay, dict) else None
                per_dependency = delay.get("per_dependency") if isinstance(delay, dict) else None
                has_per_dependency = isinstance(per_dependency, dict) and bool(per_dependency)
                # Either form is valid on its own: a process-wide ``rounds`` or a
                # ``per_dependency`` map giving individual edges their own lag.
                if not _positive_rounds(rounds) and not has_per_dependency:
                    errors.append(
                        {
                            "code": "DELAY_INVALID",
                            "path": f"openness.processes.{process.id}/dependencies/delay",
                            "message": "edge delay must be a positive number",
                        }
                    )
                if isinstance(per_dependency, dict):
                    for dep_id, value in per_dependency.items():
                        if str(dep_id) not in {str(item) for item in dependencies}:
                            errors.append(
                                {
                                    "code": "DELAY_INVALID",
                                    "path": (
                                        f"openness.processes.{process.id}"
                                        f"/dependencies/delay/per_dependency/{dep_id}"
                                    ),
                                    "message": (
                                        f"'{dep_id}' is not a declared dependency of '{process.id}'"
                                    ),
                                }
                            )
                        elif value != 0 and not _positive_rounds(value):
                            errors.append(
                                {
                                    "code": "DELAY_INVALID",
                                    "path": (
                                        f"openness.processes.{process.id}"
                                        f"/dependencies/delay/per_dependency/{dep_id}"
                                    ),
                                    "message": "edge delay must be zero or a positive number",
                                }
                            )
                elif per_dependency is not None:
                    errors.append(
                        {
                            "code": "DELAY_INVALID",
                            "path": (
                                f"openness.processes.{process.id}/dependencies/delay/per_dependency"
                            ),
                            "message": "per_dependency must map dependency ids to rounds",
                        }
                    )
            resolved_delays = edge_delays(process.dependencies, dependencies)
            for dep in dependencies:
                if dep not in process_ids:
                    errors.append(
                        {
                            "code": "REF_PROCESS",
                            "path": f"openness.processes.{process.id}",
                            "message": f"unknown dependency '{dep}'",
                        }
                    )
                else:
                    # A declared temporal delay breaks an immediate cycle, but
                    # only on the edge that actually carries it.
                    if not resolved_delays.get(str(dep)):
                        graph[process.id].add(dep)
            if process.executor.mode == "deterministic":
                # A deterministic executor is a no-op that returns {}; the engine
                # never resolves a callable for it. Declaring one reads as an
                # implementation and is decoration, so the process runs, produces
                # nothing, and the study reports on a mechanism that never fired.
                ignored = sorted(
                    key
                    for key in ("function", "entry_point")
                    if process.executor.parameters.get(key)
                )
                if ignored:
                    errors.append(
                        {
                            "code": "EXECUTOR_FUNCTION_IGNORED",
                            "path": f"openness.processes.{process.id}.executor.parameters",
                            "message": (
                                f"deterministic executor declares {', '.join(ignored)}, which "
                                "this mode ignores; use mode 'computational' with "
                                "parameters.entry_point in module:attribute form, or supply "
                                "the callable as a run-time executor override"
                            ),
                        }
                    )
            elif process.executor.supplied_at_run_time:
                # The marker says a run supplies the callable in place of the
                # inert deterministic executor. On any other mode it is
                # decoration, and could make an author believe an executor the
                # grammar cannot resolve is supplied at run time.
                errors.append(
                    {
                        "code": "EXECUTOR_MARKER_MODE",
                        "path": f"openness.processes.{process.id}.executor.supplied_at_run_time",
                        "message": (
                            f"process '{process.id}' marks its executor "
                            f"supplied_at_run_time: true, but its mode is "
                            f"'{process.executor.mode}'; the marker is accepted only on "
                            "mode 'deterministic', where it says the run supplies the "
                            "callable through an executor override"
                        ),
                    }
                )
            if process.executor.mode in {"stochastic", "computational"}:
                required_key = (
                    "function" if process.executor.mode == "stochastic" else "entry_point"
                )
                reference = str(process.executor.parameters.get(required_key, "") or "")
                if not reference or ":" not in reference:
                    errors.append(
                        {
                            "code": "EXECUTOR_UNAVAILABLE",
                            "path": f"openness.processes.{process.id}.executor.parameters",
                            "message": (
                                f"{process.executor.mode} executor requires parameters."
                                f"{required_key} in module:attribute form"
                            ),
                        }
                    )
        initialization = domain.initialization
        init_mode = (
            initialization.get("mode")
            if isinstance(initialization, dict)
            else getattr(initialization, "mode", "")
        )
        if str(init_mode or "") == "empirical":
            data_source = str(
                (
                    initialization.get("data_source")
                    if isinstance(initialization, dict)
                    else getattr(initialization, "data_source", None)
                )
                or ""
            )
            if not data_source:
                errors.append(
                    {
                        "code": "DATA_SOURCE_MISSING",
                        "path": "domain.initialization.data_source",
                        "message": "empirical initialization requires a data_source",
                    }
                )
            else:
                asset = self.source / data_source
                if not asset.resolve().is_relative_to(self.source.resolve()):
                    # Compiled clean before, yet the build embeds only data the
                    # package contains, so the run could never load it.
                    errors.append(
                        {
                            "code": "DATA_SOURCE_INVALID",
                            "path": "domain.initialization.data_source",
                            "message": (
                                f"data_source '{data_source}' is outside the package; the "
                                "build carries only data inside it, so put the asset under "
                                "data/"
                            ),
                        }
                    )
                elif not asset.is_file():
                    errors.append(
                        {
                            "code": "DATA_SOURCE_MISSING",
                            "path": "domain.initialization.data_source",
                            "message": (
                                "empirical initialization references missing data asset: "
                                f"{data_source}"
                            ),
                        }
                    )
                elif asset.suffix not in {".csv", ".parquet", ".json"}:
                    errors.append(
                        {
                            "code": "DATA_SOURCE_INVALID",
                            "path": "domain.initialization.data_source",
                            "message": f"unsupported empirical data format: {asset.suffix}",
                        }
                    )
                elif Path(os.path.normpath(data_source)).parts[:1] != ("data",):
                    # The build embeds only the package's data/ assets, so a
                    # source anywhere else compiled clean into a build that did
                    # not carry it, and every run was refused its population.
                    errors.append(
                        {
                            "code": "DATA_SOURCE_INVALID",
                            "path": "domain.initialization.data_source",
                            "message": (
                                f"data_source '{data_source}' is not under data/, and the build "
                                "embeds only data/ assets; move it there"
                            ),
                        }
                    )
                else:
                    # A link is refused here rather than resolved: `data/population.csv
                    # -> keys.env` put a credential in the build and the closure under
                    # the dataset's name, and a link to a directory reached assets the
                    # closure does not collect. The closure refuses links too; this
                    # check names the data_source so the error points at the field.
                    carried = Path(*Path(os.path.normpath(data_source)).parts[1:])
                    refusal = symlink_refusal(self.source, Path("data") / carried)
                    if refusal is not None:
                        errors.append(
                            {
                                "code": "DATA_SOURCE_INVALID",
                                "path": "domain.initialization.data_source",
                                "message": (
                                    f"data_source '{data_source}': {refusal}, and no run could "
                                    "load it"
                                ),
                            }
                        )
                    elif (reason := _exclusion_reason(Path("data") / carried)) is not None:
                        # The closure decides what the build embeds and drops this
                        # file; checking only that it exists let data/tokens.csv
                        # compile and approve, then left every run refused for a
                        # population the build did not carry.
                        errors.append(
                            {
                                "code": "DATA_SOURCE_INVALID",
                                "path": "domain.initialization.data_source",
                                "message": (
                                    f"data_source '{data_source}' is excluded from the build as "
                                    f"a {reason} file, so no run could load it; rename it"
                                ),
                            }
                        )
                    elif carried.as_posix() not in _data_manifest(self.source):
                        # The prefix test above is not carriage: a build embeds only
                        # what the closure collects, so a source it does not carry is
                        # refused here rather than at run creation.
                        errors.append(
                            {
                                "code": "DATA_SOURCE_INVALID",
                                "path": "domain.initialization.data_source",
                                "message": (
                                    f"data_source '{data_source}' is not an asset the build "
                                    "carries; the build embeds regular files it collects "
                                    "under data/, so put it there and name it directly"
                                ),
                            }
                        )
        # Kahn's algorithm; delayed edges are explicitly temporal and do not form immediate cycles.
        pending = {key: set(value) for key, value in graph.items()}
        while pending:
            ready = {key for key, deps in pending.items() if not deps}
            if not ready:
                errors.append(
                    {
                        "code": "GRAPH_IMMEDIATE_CYCLE",
                        "path": "openness.processes",
                        "message": "immediate process dependency cycle",
                    }
                )
                break
            for key in ready:
                pending.pop(key)
            for deps in pending.values():
                deps.difference_update(ready)
        return errors

    @staticmethod
    def _dict_ids(items: list[Any]) -> set[str]:
        result: set[str] = set()
        for item in items:
            if isinstance(item, dict) and item.get("id"):
                result.add(str(item["id"]))
            elif hasattr(item, "id") and item.id:
                result.add(str(item.id))
        return result

    def _validate_theory(
        self, loaded: dict[str, Any]
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Cross-layer consistency checks (XL-001..XL-005)."""
        openness = loaded["openness"]
        domain = loaded["domain"]
        theory = loaded["theory"]
        process_ids = self._ids(openness.processes)
        artifact_ids = self._dict_ids(domain.artifacts)
        state_ids = self._dict_ids(domain.states)
        attribute_ids = self._ids(domain.attributes)
        domain_ids = artifact_ids | state_ids | attribute_ids
        function_ids = {mapping.theory_function for mapping in theory.process_mappings}
        mapped_processes = {mapping.process for mapping in theory.process_mappings}
        errors: list[dict[str, Any]] = []
        warnings: list[dict[str, Any]] = []
        # A state's declared value_type is the runtime's type contract. An
        # unrecognized name used to fall back to ``object``, which accepts any
        # value: the contract silently disappeared while compilation and the
        # integrity check both passed.
        declared_datasets = {str(dataset.id) for dataset in loaded["outcomes"].datasets}
        for trace in loaded["outcomes"].traces:
            seed = str(trace.seed.dataset)
            if seed not in declared_datasets:
                errors.append(
                    {
                        "code": "TRACE_SEED_UNKNOWN",
                        "path": f"outcomes.traces.{trace.id}/seed/dataset",
                        "message": (
                            f"trace '{trace.id}' seeds from dataset '{seed}', which is not "
                            "declared in outcomes.datasets"
                        ),
                    }
                )
            unknown_labels = sorted(set(trace.labels) - process_ids)
            if unknown_labels:
                errors.append(
                    {
                        "code": "TRACE_LABEL_UNKNOWN",
                        "path": f"outcomes.traces.{trace.id}/labels",
                        "message": f"labels name processes that do not exist: {unknown_labels}",
                    }
                )
        for state in domain.states:
            declared = str(getattr(state, "value_type", "object") or "object")
            if declared not in STATE_VALUE_TYPES:
                errors.append(
                    {
                        "code": "STATE_VALUE_TYPE",
                        "path": f"domain.states.{getattr(state, 'id', '')}/value_type",
                        "message": (
                            f"unknown value_type '{declared}'; expected one of "
                            f"{sorted(STATE_VALUE_TYPES)}"
                        ),
                    }
                )
        for process in openness.processes:
            if process.executor.mode != "generative":
                continue
            missing = []
            if not process.openness_rationale:
                missing.append("openness_rationale")
            if not process.closure_rationale:
                missing.append("closure_rationale")
            if not process.context_policy:
                missing.append("context_policy")
            if not process.outputs:
                missing.append("outputs")
            if missing:
                errors.append(
                    {
                        "code": "OPENNESS_INCOMPLETE",
                        "path": f"openness.processes.{process.id}",
                        "message": f"generative process is missing: {', '.join(missing)}",
                    }
                )
        for mapping in theory.process_mappings:
            if not mapping.theory_function:
                errors.append(
                    {
                        "code": "THEORY_FUNCTION_UNMAPPED",
                        "path": f"theory.process_mappings.{mapping.process}",
                        "message": "theory function must be non-empty",
                    }
                )
            if mapping.process not in process_ids:
                errors.append(
                    {
                        "code": "THEORY_FUNCTION_UNMAPPED",
                        "path": f"theory.process_mappings.{mapping.process}",
                        "message": (
                            f"theoretical function '{mapping.theory_function}' maps to "
                            f"unknown process '{mapping.process}'"
                        ),
                    }
                )
        for mechanism in domain.mechanisms:
            mechanism_id = getattr(mechanism, "id", None) or (
                mechanism.get("id") if isinstance(mechanism, dict) else None
            )
            if not mechanism_id:
                errors.append(
                    {
                        "code": "MECHANISM_UNBOUND",
                        "path": "domain.mechanisms",
                        "message": "each mechanism requires a stable id",
                    }
                )
                continue
            implements = getattr(mechanism, "implements", None)
            if implements is None and isinstance(mechanism, dict):
                implements = mechanism.get("implements")
            if implements is None:
                continue
            if implements not in function_ids and implements not in process_ids:
                errors.append(
                    {
                        "code": "MECHANISM_UNBOUND",
                        "path": f"domain.mechanisms.{mechanism_id}",
                        "message": (
                            f"mechanism '{mechanism_id}' implements undeclared function "
                            f"or process '{implements}'"
                        ),
                    }
                )
        for feedback in theory.feedback:
            if feedback.target not in process_ids:
                errors.append(
                    {
                        "code": "FEEDBACK_CONTEXT_MISSING",
                        "path": f"theory.feedback.{feedback.source}",
                        "dependency_section": "openness",
                        "message": (
                            f"feedback target '{feedback.target}' is not a declared process"
                        ),
                    }
                )
            if feedback.source not in domain_ids:
                errors.append(
                    {
                        "code": "FEEDBACK_CONTEXT_MISSING",
                        "path": f"theory.feedback.{feedback.source}",
                        "dependency_section": "domain",
                        "message": (
                            f"feedback source '{feedback.source}' is not declared in the "
                            "domain (states, artifacts, or attributes)"
                        ),
                    }
                )
        template = self.theory_templates.get(theory.theory_family)
        if template is not None:
            missing_functions = sorted(set(template["functions"]) - function_ids)
            if missing_functions:
                errors.append(
                    {
                        "code": "THEORY_FUNCTION_MISSING",
                        "path": "theory.yaml",
                        "message": (
                            f"template '{theory.theory_family}' declares mandatory "
                            f"functions that are not mapped: {', '.join(missing_functions)}"
                        ),
                    }
                )
        for process in openness.processes:
            if process.executor.mode != "generative":
                continue
            for output in process.outputs:
                if not self._schema_exists(output.schema_ref):
                    errors.append(
                        {
                            "code": "OUTPUT_SCHEMA_MISSING",
                            "dependency_section": "schemas",
                            "path": f"openness.processes.{process.id}.outputs",
                            "message": (
                                f"generative output schema '{output.schema_ref}' has no "
                                "usable schema file; structured-output validation cannot "
                                "apply to this process"
                                + self._schema_excluded_because(output.schema_ref)
                            ),
                        }
                    )
        for process in openness.processes:
            if process.executor.mode == "generative" and process.id not in mapped_processes:
                warnings.append(
                    {
                        "code": "OPENNESS_UNJUSTIFIED",
                        "severity": "warning",
                        "path": f"openness.processes.{process.id}",
                        "message": (
                            f"generative process '{process.id}' is not referenced by any "
                            "theory process mapping; justify its openness in the theory layer"
                        ),
                    }
                )
        errors.extend(_validate_context_scope(domain))
        errors.extend(_validate_availability_rules(domain))
        errors.extend(_validate_time_indexed_context(domain))
        errors.extend(_validate_context_exchanges(domain, openness))
        # A trigger reads state fields bare, beside "condition" and "protocol".
        # A path written "state.<field>" resolves to nothing there, so the
        # trigger was silently false in every round.
        for process in openness.processes:
            trigger = process.trigger if isinstance(process.trigger, dict) else {}
            if trigger.get("type") != "condition":
                continue
            for path in _predicate_paths(trigger.get("predicate")):
                if path.split(".")[0] == "state":
                    errors.append(
                        {
                            "code": "TRIGGER_PATH_INVALID",
                            "severity": "error",
                            "path": f"openness.processes.{process.id}.trigger",
                            "message": (
                                f"trigger reads '{path}', but a trigger reads state fields "
                                f"directly: name '{path.split('.', 1)[1]}'"
                            ),
                        }
                    )
        errors.extend(_validate_operations_processes(loaded))
        errors.extend(_validate_condition_factors(loaded))
        errors.extend(_validate_factors_read(loaded))
        errors.extend(_validate_conditions_indistinguishable(loaded))
        errors.extend(_validate_input_producers(domain, openness, warnings))
        errors.extend(_validate_domain_updates(domain, openness))
        errors.extend(_validate_actor_sources(domain, openness, warnings))
        errors.extend(_validate_state_effects(openness))
        errors.extend(_validate_triggers(openness))
        errors.extend(_validate_retention(openness))
        errors.extend(_validate_retry_policies(openness))
        errors.extend(_validate_outcomes(loaded["outcomes"], domain))
        errors.extend(_validate_datasets(loaded["outcomes"], domain, openness))
        errors.extend(_validate_run_length(loaded["protocol"], warnings))
        errors.extend(_validate_engine_fields(openness, self.source))
        warnings.extend(_advise_rounds_without_repeat(openness))
        warnings.extend(_advise_engine_fields_left_to_model(openness))
        warnings.extend(_advise_unsupported_model_providers(loaded["models"]))
        warnings.extend(_advise_reads_many_writes_one(openness, self.source))
        errors.extend(_validate_dependencies(openness))
        errors.extend(_validate_inert_deterministic_processes(openness))
        warnings.extend(_advise_unwritten_states(domain, openness))
        warnings.extend(_advise_dead_context_policies(domain, openness))
        warnings.extend(_advise_unfed_feedback_slots(domain, loaded["theory"]))
        warnings.extend(_advise_unbounded_exchanges(domain))
        warnings.extend(_advise_unbounded_context(domain))
        warnings.extend(_advise_empirical_envelope(domain, openness))
        timing_policies: dict[str, Mapping[str, Any]] = {
            name: {"allow": []} for name in ("private", "public", "none")
        }
        timing_policies.update(
            {str(policy.get("id")): policy for policy in _resolve_context_policies(domain)}
        )
        timing_errors, timing_warnings = timing_diagnostics(
            [process.model_dump(mode="json") for process in openness.processes], timing_policies
        )
        errors.extend(timing_errors)
        warnings.extend(timing_warnings)
        # A malformed role template would otherwise raise at the first model
        # call, after the run has started and that call has been paid for.
        for prompt_path in sorted((self.source / "prompts").glob("*.txt")):
            if _exclusion_reason(Path("prompts") / prompt_path.name) is not None:
                continue
            try:
                split_prompt_roles(prompt_path.read_text())
            except ValueError as exc:
                errors.append(
                    {
                        "code": "PROMPT_TEMPLATE_INVALID",
                        "severity": "error",
                        "path": f"prompts/{prompt_path.name}",
                        "message": str(exc),
                    }
                )
        errors.extend(_validate_prompt_context(self.source, openness, domain))
        errors.extend(_validate_context_allow(domain))
        # Feedback bindings are merged into processes after validation, so the
        # state a slot carries is passed in rather than read from the process.
        feedback_reads: dict[str, set[str]] = {}
        for binding in getattr(loaded["theory"], "feedback", None) or []:
            execution = getattr(binding, "execution", None)
            source = getattr(execution, "source", None) if execution is not None else None
            consumer = (
                getattr(execution, "consumer_process", None) if execution is not None else None
            )
            if isinstance(source, dict) and str(source.get("kind")) == "state" and source.get("id"):
                target = str(consumer or getattr(binding, "target", ""))
                feedback_reads.setdefault(target, set()).add(str(source["id"]))
        measurement_errors, measurement_warnings = measurement_diagnostics(
            [process.model_dump(mode="json") for process in openness.processes],
            timing_policies,
            feedback_reads,
        )
        errors.extend(measurement_errors)
        warnings.extend(measurement_warnings)
        warnings.extend(_advise_dropped_artifact_value(loaded["outcomes"]))
        state_types = {str(state.id): str(state.value_type) for state in domain.states}
        schema_catalog = _schema_catalog(self.source)
        for process in openness.processes:
            # An increment's ``from`` is judged against the schema of the output
            # the effect reads, keyed by the output's artifact type.
            output_schemas = {
                str(output.artifact_type): schema_catalog.get(str(output.schema_ref))
                for output in process.outputs
            }
            for problem in model_effect_problems(
                process.model_dump(mode="json"), state_types, output_schemas
            ):
                errors.append(
                    {
                        "code": "STATE_EFFECT_INVALID",
                        "severity": "error",
                        "path": f"openness.processes.{process.id}.state_effects",
                        "message": f"process '{process.id}': {problem}",
                    }
                )
        return errors, warnings

    def _compile_theory_execution(self, loaded: dict[str, Any]) -> Any:
        """Compile explicit theory execution bindings into a versioned plan.

        The plan is a derived, inspectable artifact: it records precedence
        edges, feedback-context bindings, verified mechanism bindings and
        annotation-only declarations, plus coverage and validation issues.
        """
        openness = loaded["openness"]
        theory = loaded["theory"]
        process_ids = self._ids(openness.processes)
        existing_dependencies, mechanism_ids = read_declared_theory_inputs(loaded)
        theory_dict = theory.model_dump(mode="json")
        return compile_theory_execution(
            theory_dict,
            known_processes=process_ids,
            known_mechanisms=mechanism_ids,
            existing_dependencies=existing_dependencies,
        )

    def _prompt_exists(self, prompt_ref: str) -> bool:
        # Prompts are plain-text templates, and only prompts/<ref>.txt is compiled
        # into prompt_templates.json. Accepting other suffixes here let a package
        # compile while its template silently went missing (H1).
        path = self.source / "prompts" / f"{prompt_ref}.txt"
        return _exact_file(path) and _exclusion_reason(Path("prompts") / path.name) is None

    def _prompt_variants(self, prompt_ref: str) -> list[str]:
        """Prompt files for ``prompt_ref`` that are not the compiled ``.txt`` form."""
        prompt_dir = self.source / "prompts"
        return [
            f"prompts/{prompt_ref}{suffix}"
            for suffix in ("", ".yaml", ".yml", ".json")
            if (prompt_dir / f"{prompt_ref}{suffix}").is_file()
        ]

    def _schema_files(self, schema_ref: str) -> list[Path]:
        schema_dir = self.source / "schemas"
        suffixes = ("", ".yaml", ".yml", ".json")
        return [
            schema_dir / f"{schema_ref}{suffix}"
            for suffix in suffixes
            if _exact_file(schema_dir / f"{schema_ref}{suffix}")
        ]

    def _schema_exists(self, schema_ref: str) -> bool:
        # Only a file the closure will carry. _schema_catalog and the closure
        # drop what _exclusion_reason calls a credential, and this check did
        # not: schemas/tokens.yaml was certified, then left out of schemas.json,
        # and the process ran with no output schema at all -- the model's output
        # committed unvalidated, with no repair and no failure. _prompt_exists
        # already applied the filter.
        return any(
            _exclusion_reason(Path("schemas") / path.name) is None
            for path in self._schema_files(schema_ref)
        )

    def _schema_excluded_because(self, schema_ref: str) -> str:
        """Why a schema file that is present will not be built, or ''."""
        for path in self._schema_files(schema_ref):
            reason = _exclusion_reason(Path("schemas") / path.name)
            if reason is not None:
                return (
                    f"; schemas/{path.name} exists but is excluded from the build as a "
                    f"{reason} file, so rename it"
                )
        return ""

    def compile(self, output: str | Path) -> StudyBuild:
        # What the package held before anything was parsed. Validation reads the
        # specifications, prompts, schemas and data from disk, and the closure
        # is read afterwards; a file edited in between was validated as one
        # thing and pinned as another. The two are compared once the closure is
        # built. A package the closure refuses is left for validation to
        # report, which names the field at fault.
        try:
            closure_before: Any = build_package_closure(self.source)
            digest_before: str | None = closure_before.digest
        except ValueError:
            closure_before = None
            digest_before = None
        loaded = self._load()
        errors = self._validate(loaded)
        if closure_before is not None:
            # Declarations are read as data from the bytes the closure pins, and
            # the module is parsed with ast: no package code is imported or run.
            errors.extend(
                _validate_declarations(loaded, closure_before.contents, self.package_provenance)
            )
            errors.extend(
                _undeclared_package_code_issues(
                    loaded, closure_before.contents, self.package_provenance
                )
            )
        errors.extend(self._unread)
        theory_errors, theory_warnings = self._validate_theory(loaded)
        errors.extend(theory_errors)
        # Compile-time theory execution plan (G2/THY-001): researcher-approved
        # execution bindings compile into schedule edges, context bindings and
        # verified mechanisms; unsupported or unresolved bindings fail here.
        theory_plan = self._compile_theory_execution(loaded)
        for issue in theory_plan.issues:
            if issue.code != "THEORY_ANNOTATION_WITHOUT_REASON":
                errors.append(
                    {
                        "code": issue.code,
                        "severity": "error",
                        "path": f"/theory/{issue.declaration_type}/{issue.declaration_id or ''}",
                        "message": issue.message,
                    }
                )
        # Executable state-feedback bindings must be visible to the consumer:
        # its context policy must expose every declared feedback slot under the
        # ``feedback`` namespace, otherwise the injected value would silently
        # never reach the process (XL-004/THY-006).
        if theory_plan.feedback_bindings:
            resolved_policies = _resolve_context_policies(loaded["domain"])
            policies_by_id = {str(policy.get("id", "")): policy for policy in resolved_policies}
            for (
                declaration_id,
                _source_id,
                consumer,
                slot,
                _lag,
                _initial,
            ) in theory_plan.feedback_bindings:
                consumer_process = next(
                    (p for p in loaded["openness"].processes if str(p.id) == str(consumer)),
                    None,
                )
                policy_id = (
                    str(consumer_process.context_policy) if consumer_process is not None else ""
                )
                policy = policies_by_id.get(policy_id, {})
                allow = policy.get("allow", ()) if isinstance(policy, Mapping) else ()
                if f"feedback.{slot}" not in allow and "feedback" not in allow:
                    errors.append(
                        {
                            "code": "THEORY_FEEDBACK_POLICY_MISSING",
                            "severity": "error",
                            "path": f"/theory/feedback/{declaration_id}",
                            "message": (
                                f"feedback binding '{declaration_id}' injects slot "
                                f"'{slot}' into consumer '{consumer}' but its context "
                                f"policy '{policy_id}' does not declare "
                                f"'feedback.{slot}' in allow; add it so the injected "
                                "prior-round state is actually visible to the process"
                            ),
                        }
                    )
        # Compile-time schema checks: every declared schema must be a valid
        # Draft 2020-12 schema in the package dialect (SCH-001/004).
        try:
            PackageSchemaCatalog(_schema_catalog(self.source))
        except SchemaValidationError as exc:
            errors.append(
                {
                    "code": exc.code,
                    "severity": "error",
                    "path": f"/schemas/{exc.schema_id}",
                    "message": str(exc),
                }
            )
        if errors:
            raise ValidationIssue(
                [
                    ValidationRecord(
                        e["code"],
                        e.get("severity", "error"),
                        # Hard-coding openness.yaml blamed one layer for every
                        # compile error, including errors in the others.
                        _source_file_for(e.get("path", "/")),
                        e.get("path", "/"),
                        tuple(e.get("related_ids", ())),
                        e["message"],
                        "Update the referenced canonical artifact or declaration.",
                    )
                    for e in errors
                ],
                tuple(
                    str(e["dependency_section"]) if e.get("dependency_section") else None
                    for e in errors
                ),
            )
        canonical = {name: model.model_dump(mode="json") for name, model in loaded.items()}
        # One read of the package. The build hash used to read prompts, schemas
        # and data again later, so a file that changed mid-compile could make
        # the hash describe bytes the closure does not hold.
        package_closure = build_package_closure(self.source)
        if digest_before is not None and package_closure.digest != digest_before:
            raise ValueError(
                "PACKAGE_CHANGED: the package changed while it was being compiled, so what "
                "was validated is not what would be pinned; compile it again"
            )
        # The build source hash covers every execution-relevant input: canonical
        # models (including extension namespaces), normalized prompts, parsed
        # schemas, empirical data digests and carried study code. The code entry
        # is left out when no code is carried, so a code-free package keeps the
        # source hash and build hash it had before code was collected at all.
        hash_inputs: dict[str, Any] = {
            **canonical,
            # Filtered as the build's templates and closure are: hashing a
            # prompt file the build excludes made build identity depend on
            # content the build does not carry.
            "prompts": _prompts_from_contents(package_closure.contents),
            "schemas": _schemas_from_contents(package_closure.contents),
            "data_manifest": _data_manifest_from_contents(package_closure.contents),
        }
        code_manifest = _code_manifest_from_contents(package_closure.contents)
        if code_manifest:
            hash_inputs["code_manifest"] = code_manifest
        source_hash = hashlib.sha256(
            json.dumps(
                hash_inputs,
                sort_keys=True,
                separators=(",", ":"),
            ).encode()
        ).hexdigest()
        build_hash = hashlib.sha256(f"{self.compiler_version}:{source_hash}".encode()).hexdigest()
        target = Path(output)
        if target.exists():
            raise ValueError("BUILD_EXISTS: refusing unsafe overwrite")
        # Each entry reports the delay of THAT edge, not the process's delay
        # block copied onto every edge, so the inspectable graph matches what
        # the scheduler enforces.
        theory_functions = {
            mapping.process: mapping.theory_function
            for mapping in loaded["theory"].process_mappings
        }
        # THY-004: theory edges apply to the *compiled process definitions*
        # (processes.json), which is the schedule the runtime Scheduler reads.
        # Zero-lag edges become ordinary dependencies; positive-lag edges use
        # the scheduler's native per-process delay (dependencies.delay) so the
        # consumer does not run until ``lag`` rounds after the producer.
        theory_after: dict[str, list[str]] = {}
        # Lag belongs to the individual precedence relation, so it is recorded
        # per producer edge. Collapsing it into one process-level number made
        # two relations into the same consumer share the larger lag and imposed
        # that lag on the consumer's unrelated dependencies.
        theory_lag: dict[str, dict[str, int]] = {}
        for producer, consumer, lag in theory_plan.precedence_edges:
            theory_after.setdefault(str(consumer), []).append(str(producer))
            if lag > 0:
                edges = theory_lag.setdefault(str(consumer), {})
                edges[str(producer)] = max(edges.get(str(producer), 0), int(lag))
        # Executable state-feedback bindings ride on the consumer process so
        # the runtime can inject prior-round state into the declared context
        # slot (source validated against the domain in _validate_theory).
        theory_feedback: dict[str, list[dict[str, Any]]] = {}
        for (
            declaration_id,
            source_id,
            consumer,
            slot,
            lag,
            initial,
        ) in theory_plan.feedback_bindings:
            theory_feedback.setdefault(consumer, []).append(
                {
                    "declaration_id": declaration_id,
                    "source": source_id,
                    "context_slot": slot,
                    "lag_rounds": lag,
                    "initial": initial,
                }
            )
        compiled_processes = []
        for process in loaded["openness"].processes:
            record = process.model_dump(mode="json")
            if process.id in theory_functions:
                record["theory_function"] = theory_functions[process.id]
            theory_deps = theory_after.get(str(process.id), [])
            if theory_deps:
                added = [dep for dep in theory_deps if dep != str(process.id)]
                current_after = list(record.get("dependencies", {}).get("after", []))
                merged = sorted(set(current_after).union(added))
                record.setdefault("dependencies", {})
                record["dependencies"]["after"] = merged
                lags = theory_lag.get(str(process.id), {})
                if lags:
                    existing_delay = record["dependencies"].get("delay") or {}
                    if not isinstance(existing_delay, dict):
                        existing_delay = {}
                    per_dependency = dict(existing_delay.get("per_dependency") or {})
                    for producer, lag in lags.items():
                        per_dependency[producer] = max(
                            int(per_dependency.get(producer, 0) or 0), int(lag)
                        )
                    merged_delay: dict[str, Any] = {"per_dependency": per_dependency}
                    rounds = existing_delay.get("rounds")
                    if isinstance(rounds, int | float) and not isinstance(rounds, bool):
                        merged_delay["rounds"] = rounds
                    record["dependencies"]["delay"] = merged_delay
            feedback = theory_feedback.get(str(process.id))
            if feedback:
                record.setdefault("theory_feedback", []).extend(feedback)
            compiled_processes.append(record)
        # The inspectable graph is derived from the FINAL compiled records —
        # the same dependencies and delays processes.json hands the scheduler.
        # Building it from the pre-merge declarations omitted every theory edge
        # that carries a lag, so the graph reported processes as independent
        # while the runtime enforced an ordering between them.
        process_graph: dict[str, list[dict[str, Any]]] = {}
        for record in compiled_processes:
            dependencies = record.get("dependencies") or {}
            after = sorted(str(dep) for dep in dependencies.get("after", []))
            resolved = edge_delays(dependencies, after)
            process_graph[str(record["id"])] = [
                {
                    "dependency": dep,
                    "delayed": bool(resolved.get(dep)),
                    "delay": {"rounds": resolved[dep]} if resolved.get(dep) else None,
                }
                for dep in after
            ]
        # The declared edges were checked for immediate cycles, and the theory
        # edges separately, but never the two merged: a declared a->b and a
        # zero-lag theory b->a compiled, and the scheduler refused the build only
        # when a run was created from it.
        pending = {
            pid: {
                edge["dependency"]
                for edge in edges
                if not edge["delayed"] and edge["dependency"] in process_graph
            }
            for pid, edges in process_graph.items()
        }
        while pending:
            ready = {pid for pid, deps in pending.items() if not deps}
            if not ready:
                cycle = sorted(pending)
                raise ValidationIssue(
                    [
                        ValidationRecord(
                            "GRAPH_IMMEDIATE_CYCLE",
                            "error",
                            "openness.yaml",
                            "openness.processes",
                            tuple(cycle),
                            "declared dependencies and zero-lag theory edges together form "
                            "an immediate cycle; these processes are in it or wait on it: "
                            f"{', '.join(cycle)}",
                            "Give one edge in the cycle a lag, or remove it.",
                        )
                    ]
                )
            for pid in ready:
                pending.pop(pid)
            for deps in pending.values():
                deps.difference_update(ready)
        files = {
            "processes.json": compiled_processes,
            "model_profiles.json": [
                profile.model_dump(mode="json") for profile in loaded["models"].models
            ],
            "prompt_templates.json": dict(
                sorted(_prompts_from_contents(package_closure.contents).items())
            ),
            "process_graph.json": process_graph,
            "context_policies.json": _resolve_context_policies(loaded["domain"]),
            "state_model.json": [
                state.model_dump(mode="json") for state in loaded["domain"].states
            ],
            "artifact_catalog.json": [
                a.model_dump(mode="json") for a in loaded["domain"].artifacts
            ],
            "outcome_plan.json": {
                "datasets": [d.model_dump(mode="json") for d in loaded["outcomes"].datasets],
                "outcomes": [o.model_dump(mode="json") for o in loaded["outcomes"].outcomes],
                "traces": [t.model_dump(mode="json") for t in loaded["outcomes"].traces],
            },
            "protocol.json": loaded["protocol"].model_dump(mode="json"),
            "initialization.json": (
                loaded["domain"].initialization.model_dump(mode="json")
                if hasattr(loaded["domain"].initialization, "model_dump")
                else loaded["domain"].initialization
            ),
            "data_manifest.json": _data_manifest_from_contents(package_closure.contents),
            "schemas.json": _schemas_from_contents(package_closure.contents),
            "validation_report.json": {
                "valid": True,
                "errors": [],
                "warnings": [
                    {
                        "code": item["code"],
                        "severity": "warning",
                        "path": item.get("path", "/"),
                        "message": item["message"],
                    }
                    for item in theory_warnings
                ],
            },
        }
        files["theory_execution_plan.json"] = theory_plan.to_dict()
        manifest = {
            "build_hash": build_hash,
            "compiler_version": self.compiler_version,
            "source_hash": source_hash,
            "study_id": loaded["study"].study_id,
            "canonical_artifacts": sorted(canonical),
        }
        # The closure was built before the source hash, from the same bytes.
        manifest["package_closure_digest"] = package_closure.digest
        if package_closure.excluded:
            manifest["package_files_excluded"] = [
                {"path": path, "reason": reason} for path, reason in package_closure.excluded
            ]
        files["package_closure.json"] = package_closure.manifest
        files["build_manifest.json"] = manifest
        # The temporary build exists only while it is written, and is removed on
        # any failure. Removing its children one level deep raised on the nested
        # closure and data directories, replacing the original error and leaking
        # the directory; a validation error raised after it was made leaked it too.
        temp = Path(tempfile.mkdtemp(prefix=f".{target.name}.", dir=target.parent))
        try:
            integrity = {}
            # The bytes the closure hashed, not a second read of the package: a
            # file that changes while compiling would otherwise be copied under a
            # digest of the bytes it no longer has.
            pinned = package_closure.contents
            # Only data the closure admits is embedded, so a file excluded from the
            # closure (an .env, an unsupported type) never reaches the build either.
            for asset in package_closure.manifest["assets"]:
                asset_path = Path(asset["path"])
                if not asset_path.parts or asset_path.parts[0] != "data":
                    continue
                destination = temp / asset_path
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_bytes(pinned[str(asset["path"])])
                destination.chmod(stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
            # Preserve original package asset bytes inside the build's closure dir.
            for asset in package_closure.manifest["assets"]:
                destination = temp / "closure" / Path(asset["path"])
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_bytes(pinned[str(asset["path"])])
                destination.chmod(stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
            for filename, value in files.items():
                path = temp / filename
                path.write_text(json.dumps(value, sort_keys=True, indent=2) + "\n")
                path.chmod(stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
                integrity[filename] = hashlib.sha256(path.read_bytes()).hexdigest()
            integrity["manifest_hash"] = integrity["build_manifest.json"]
            embedded_data = temp / "data"
            if embedded_data.is_dir():
                for asset in sorted(embedded_data.rglob("*")):
                    if asset.is_file():
                        integrity[f"data/{asset.relative_to(embedded_data).as_posix()}"] = (
                            hashlib.sha256(asset.read_bytes()).hexdigest()
                        )
            integrity_path = temp / "integrity_manifest.json"
            integrity_path.write_text(json.dumps(integrity, sort_keys=True, indent=2) + "\n")
            integrity_path.chmod(stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
            os.replace(temp, target)
        except BaseException:
            shutil.rmtree(temp, ignore_errors=True)
            raise
        return StudyBuild(loaded["study"].study_id, build_hash, target, manifest)

    @staticmethod
    def _verify_closure(root: Path, authenticated: bool) -> None:
        """Authenticate the copied package bytes under ``closure/``.

        The integrity manifest covered only the build's own files, so a tampered
        ``closure/study.yaml`` verified clean and was exported as the study that
        ran. ``package_closure.json`` is itself in the manifest and records each
        asset's digest, so every closure member is checked against it, and a
        member it does not list is refused.
        """
        closure_dir = root / "closure"
        present = (
            {
                path.relative_to(closure_dir).as_posix()
                for path in closure_dir.rglob("*")
                if path.is_file() or path.is_symlink()
            }
            if closure_dir.is_dir()
            else set()
        )
        if not authenticated:
            if present:
                raise ValueError("BUILD_INTEGRITY: closure present without package_closure.json")
            return
        closure = json.loads((root / "package_closure.json").read_text())
        listed: dict[str, str] = {
            str(asset["path"]): str(asset["digest"]) for asset in closure.get("assets", [])
        }
        if not present:
            # A build whose closure lists nothing carries nothing. One that lists
            # assets and carries none has lost every pinned package byte: the
            # early return let `rm -rf closure/` verify clean, so a build could
            # report itself intact while the study it claims to be was gone.
            # Every build the compiler writes copies each listed asset, and an
            # import restores them or refuses, so nothing legitimate is refused.
            if listed:
                raise ValueError(
                    f"BUILD_INTEGRITY: closure/ is missing all {len(listed)} package "
                    "assets package_closure.json lists"
                )
            return
        unexpected = sorted(present - set(listed))
        if unexpected:
            raise ValueError(f"BUILD_INTEGRITY: unexpected closure member {unexpected[0]}")
        for relative, digest in listed.items():
            member = closure_dir / relative
            if member.is_symlink() or not member.is_file():
                raise ValueError(f"BUILD_INTEGRITY: closure/{relative} missing")
            hasher = hashlib.sha256()
            with member.open("rb") as handle:
                for chunk in iter(lambda: handle.read(1 << 20), b""):
                    hasher.update(chunk)
            if hasher.hexdigest() != digest:
                raise ValueError(f"BUILD_INTEGRITY: closure/{relative}")

    @staticmethod
    def verify_build(path: str | Path) -> bool:
        root = Path(path)
        try:
            expected = json.loads((root / "integrity_manifest.json").read_text())
            required = {
                "build_manifest.json",
                "processes.json",
                "process_graph.json",
                "context_policies.json",
                "state_model.json",
                "artifact_catalog.json",
                "outcome_plan.json",
                "protocol.json",
                "validation_report.json",
            }
            optional = {
                "model_profiles.json",
                "prompt_templates.json",
                "initialization.json",
                "data_manifest.json",
                "schemas.json",
                "package_closure.json",
                "theory_execution_plan.json",
                # Written only by an import that restored carried outside code;
                # compiled builds never carry it. Listing it here lets the
                # restored record be authenticated like the rest of the build.
                "outside_code.json",
            }
            expected_keys = set(expected) - {"manifest_hash"}
            if not expected_keys <= (required | optional):
                unknown = expected_keys - (required | optional)
                closure_unknown = [
                    name
                    for name in unknown
                    if str(name).startswith("closure/") or str(name).startswith("data/")
                ]
                if len(closure_unknown) != len(unknown):
                    raise ValueError("BUILD_INTEGRITY: unexpected expected-file set")
            if not required <= expected_keys:
                raise ValueError("BUILD_INTEGRITY: incomplete expected-file set")
            for name, digest in expected.items():
                if name == "manifest_hash":
                    continue
                actual = hashlib.sha256((root / name).read_bytes()).hexdigest()
                if actual != digest:
                    raise ValueError(f"BUILD_INTEGRITY: {name}")
            if expected["manifest_hash"] != expected["build_manifest.json"]:
                raise ValueError("BUILD_INTEGRITY: manifest authentication failed")
            StudyCompiler._verify_closure(root, "package_closure.json" in expected)
            return True
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError("BUILD_INTEGRITY: malformed or incomplete build") from exc


class StudyBuild:
    def __init__(self, study_id: str, build_hash: str, path: Path, manifest: dict[str, Any]):
        self.study_id, self.build_hash, self.path, self.manifest = (
            study_id,
            build_hash,
            path,
            manifest,
        )
