"""Measurement isolation: what a measurement observes must not steer behaviour.

A process declared ``measurement: true`` produces a research observable. If its
artifacts or state writes reach a process that is not itself a measurement, the
observable has become part of the mechanism it measures, and results can no
longer say what the measure alone would have shown. That is sometimes the
design -- a detector's score is both the outcome measure and, under governance,
the input to a sanction -- so the use must be declared on the consuming process
(``measurement_use``), with a rationale and, where the design applies it only in
some conditions or rounds, a ``when`` predicate the runtime enforces.

What is checked: a consumer's declared inputs; its context policy's allowed
paths, scope selectors and availability predicates; its trigger predicate; the
state its actor selector is drawn from; the state a declared feedback slot
carries; and a policy admitting the measurement's own exchanges.

What is not: channels no declaration describes. An executor that emits events or
scheduling effects, or that commits an artifact its process never declared as an
output, can still steer behaviour -- which is why a measurement declaring no
outputs at all is reported.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

from genesis.information_timing import WHOLE_STATE, _state_field, written_fields


def produced_refs(process: Mapping[str, Any]) -> set[str]:
    """The references a process's artifacts resolve under: its id and output types."""
    refs = {str(process.get("id"))}
    for output in process.get("outputs") or ():
        if isinstance(output, Mapping) and output.get("artifact_type"):
            refs.add(str(output["artifact_type"]))
    # The runtime stores an artifact for any catalog-named output key, whatever
    # produced it -- so a retry fallback or a recorded_artifact executor's
    # declared outputs are production channels too. Reading only `outputs`
    # let a measurement's artifact reach a consumer gated off it whenever it
    # arrived through one of these, which is the leak isolation exists to stop.
    executor = process.get("executor")
    parameters = executor.get("parameters") if isinstance(executor, Mapping) else None
    retry = process.get("retry_policy")
    for channel in (
        parameters.get("outputs") if isinstance(parameters, Mapping) else None,
        retry.get("fallback_outputs") if isinstance(retry, Mapping) else None,
    ):
        if isinstance(channel, Mapping | list | tuple):
            refs.update(str(name) for name in channel)
    return refs


def measurement_diagnostics(
    processes: Iterable[Mapping[str, Any]],
    policies: Mapping[str, Mapping[str, Any]],
    feedback: Mapping[str, Iterable[str]] | None = None,
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """Compiler errors and advisories for measurement isolation.

    ``feedback`` maps a consumer process to the state fields a declared theory
    feedback slot injects into its context. Those bindings are merged after this
    runs, so they are passed in rather than read from the process.
    """
    from genesis.runtime import _validate_condition

    listed = [process for process in processes if isinstance(process, Mapping)]
    measurements = {str(p.get("id")): p for p in listed if p.get("measurement") is True}
    feedback_reads = {
        str(key): {str(item) for item in value} for key, value in (feedback or {}).items()
    }
    errors: list[dict[str, str]] = []
    warnings: list[dict[str, str]] = []
    for process_id, measurement in measurements.items():
        if not (measurement.get("outputs") or ()):
            warnings.append(
                _issue(
                    "MEASUREMENT_OUTPUTS_UNDECLARED",
                    f"openness.processes.{process_id}.outputs",
                    f"measurement '{process_id}' declares no outputs, so an artifact it commits "
                    "cannot be recognised as its own and a process reading that artifact will "
                    "not be reported",
                    severity="warning",
                )
            )
    for process in listed:
        process_id = str(process.get("id"))
        path = f"openness.processes.{process_id}.measurement_use"
        uses = {
            str(use.get("source")): use
            for use in process.get("measurement_use") or ()
            if isinstance(use, Mapping)
        }
        for source, use in uses.items():
            if source not in measurements:
                errors.append(
                    _issue(
                        "MEASUREMENT_USE_INVALID",
                        path,
                        f"process '{process_id}' declares a use of '{source}', which is not a "
                        "measurement process",
                    )
                )
            if use.get("when") is not None:
                try:
                    _validate_condition(use["when"])
                except ValueError as exc:
                    errors.append(
                        _issue(
                            "MEASUREMENT_USE_INVALID",
                            path,
                            f"process '{process_id}' use of '{source}': {exc}",
                        )
                    )
        if process.get("measurement") is True:
            continue
        inputs = {str(ref) for ref in process.get("inputs") or ()}
        policy = policies.get(str(process.get("context_policy", "private"))) or {}
        allowed = [str(item) for item in policy.get("allow") or ()]
        # A scope selector and an availability predicate read state just as an
        # allowed path does: a feed scoped by the detector's scores is steered
        # by the measurement even though the policy never admits that field.
        allowed += _policy_state_reads(policy)
        # A trigger predicate and an actor selector read state as surely as a
        # context path: one decides whether the process runs at all, the other
        # who acts.
        allowed += _process_state_reads(process)
        carried = feedback_reads.get(process_id, set())
        exchanges_of = {
            str(item).split(".")[1]
            for item in allowed
            if str(item).startswith("exchanges.") and len(str(item).split(".")) > 1
        }
        for source, measurement in measurements.items():
            artifact_reads = sorted(inputs & produced_refs(measurement))
            if source in exchanges_of:
                # An exchange carries what the measurement was given and what it
                # answered, which is its output by another route.
                artifact_reads.append(f"exchanges.{source}")
            writes = written_fields(measurement)
            state_reads = sorted(
                {
                    field
                    for item in allowed
                    for field in (
                        writes if _state_field(item) == WHOLE_STATE else {_state_field(item)}
                    )
                    if field in writes
                }
                | (carried & writes)
            )
            if not artifact_reads and not state_reads:
                if source in uses:
                    warnings.append(
                        _issue(
                            "MEASUREMENT_USE_UNUSED",
                            path,
                            f"process '{process_id}' declares a use of '{source}' but reads "
                            "none of its artifacts or state",
                            severity="warning",
                        )
                    )
                continue
            reads = ", ".join(
                [f"input '{ref}'" for ref in artifact_reads]
                + [f"state '{field}'" for field in state_reads]
            )
            declared_use = uses.get(source)
            if declared_use is None:
                errors.append(
                    _issue(
                        "MEASUREMENT_LEAK",
                        f"openness.processes.{process_id}",
                        f"process '{process_id}' reads measurement '{source}' ({reads}); a "
                        "measurement must not steer behaviour unless the use is declared in "
                        "measurement_use with a rationale",
                    )
                )
            elif declared_use.get("when") is not None and f"exchanges.{source}" in artifact_reads:
                errors.append(
                    _issue(
                        "MEASUREMENT_USE_INVALID",
                        path,
                        f"process '{process_id}' limits its use of '{source}' with 'when', but "
                        f"reads exchanges.{source}, and exchanges cannot be withheld per "
                        "condition; read it as an input artifact instead",
                    )
                )
            elif declared_use.get("when") is not None and state_reads:
                errors.append(
                    _issue(
                        "MEASUREMENT_USE_INVALID",
                        path,
                        f"process '{process_id}' limits its use of '{source}' with 'when', but "
                        f"reads its state ({', '.join(state_reads)}), which cannot be withheld "
                        "per condition; read it as an input artifact instead",
                    )
                )
    return errors, warnings


def withheld_sources(
    process: Mapping[str, Any],
    *,
    phase: Any,
    condition: Mapping[str, Any],
) -> frozenset[str]:
    """The measurement processes whose declared use does not apply now.

    The gate used to answer a different question -- which record *types* to
    hide -- and that choice failed both ways. It could not hide a type another
    process also produced without starving that process, so it hid nothing and
    the measurement leaked; and it hid a consumer's own records of the same
    type. A use names a source process, and every stored record names the
    process that produced it, so the gate is expressed in those terms instead.
    """
    from genesis.runtime import _evaluate_condition

    uses = [
        use
        for use in process.get("measurement_use") or ()
        if isinstance(use, Mapping) and use.get("when") is not None
    ]
    if not uses:
        return frozenset()
    namespace = {"condition": condition_namespace(condition), "protocol": {"phase": phase}}
    return frozenset(
        str(use.get("source")) for use in uses if not _evaluate_condition(use["when"], namespace)
    )


def withhold_instances(
    resolved: Mapping[str, Mapping[str, Any]], sources: frozenset[str]
) -> dict[str, Mapping[str, Any]]:
    """Resolved records less those a withheld measurement produced."""
    if not sources:
        return dict(resolved)
    return {
        instance_id: record
        for instance_id, record in resolved.items()
        if str(record.get("producer_process")) not in sources
    }


def condition_namespace(condition: Mapping[str, Any]) -> dict[str, Any]:
    """A run condition as a ``when`` predicate reads it.

    A factor-based protocol resolves a condition to ``{id, factors}``, so a
    predicate written the obvious way -- ``condition.governance`` -- matched
    nothing and the gate stayed shut in exactly the condition it named. The
    factors are exposed alongside the condition's own keys.
    """
    from genesis.runtime import _plain

    plain = _plain(condition)
    if not isinstance(plain, dict):
        return {}
    factors = plain.get("factors")
    return {**(factors if isinstance(factors, dict) else {}), **plain}


def _process_state_reads(process: Mapping[str, Any]) -> list[str]:
    """State paths a process reads outside its context: trigger and actor source."""
    from genesis.information_timing import _predicate_paths

    found: list[str] = []
    trigger = process.get("trigger")
    if isinstance(trigger, Mapping) and trigger.get("type") == "condition":
        found.extend(_predicate_paths(trigger.get("predicate")))
    actors = process.get("actors")
    if isinstance(actors, Mapping) and actors.get("source"):
        found.append(str(actors["source"]))
    per = actors.get("per") if isinstance(actors, Mapping) else None
    if isinstance(per, Mapping) and per.get("source"):
        found.append(str(per["source"]))
    return found


def _policy_state_reads(policy: Mapping[str, Any]) -> list[str]:
    """State paths a policy reads outside ``allow``: scope selectors and availability.

    A scope ``in`` may hold an ``actor_record`` entry such as
    ``{actor_record: state.users, list: follows}`` (CTX-002). It reads the
    population state it names -- the same read a string selector into that
    state makes -- so the entry contributes ``state.users`` and never the text
    of the mapping. Its four compile codes are ``CONTEXT_SCOPE_INVALID``,
    ``CONTEXT_SCOPE_STATE_UNKNOWN``, ``CONTEXT_SCOPE_FIELD_UNKNOWN`` and
    ``CONTEXT_SCOPE_LIST_UNKNOWN``.
    """
    from genesis.information_timing import _availability_conditions, _predicate_paths

    found: list[str] = []
    scope = policy.get("scope")
    if isinstance(scope, Mapping):
        for rule in scope.values():
            selectors = rule.get("in") if isinstance(rule, Mapping) else None
            if isinstance(selectors, str):
                selectors = [selectors]
            elif isinstance(selectors, Mapping):
                selectors = [selectors]
            for selector in selectors if isinstance(selectors, list | tuple) else ():
                if isinstance(selector, Mapping):
                    actor_record = selector.get("actor_record")
                    if isinstance(actor_record, str) and actor_record:
                        found.append(actor_record)
                    continue
                text = str(selector).replace("${actor}", "actor")
                if text.split(".")[0] == "protocol":
                    # ``protocol.phase`` is the scheduler's clock, not a state a
                    # measurement process writes. Reading it as a read of a state
                    # named ``protocol`` reported a leak that does not exist.
                    continue
                found.append(text)
    for conditions in _availability_conditions(policy):
        found.extend(_predicate_paths(conditions.get("predicate")))
    return found


def _issue(code: str, path: str, message: str, *, severity: str = "error") -> dict[str, str]:
    return {"code": code, "severity": severity, "path": path, "message": message}
