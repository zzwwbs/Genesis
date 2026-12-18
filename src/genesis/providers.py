"""Provider-neutral local adapters.

The port intentionally has no network or credential concerns; external adapters can
implement the same request/response dataclasses later.
"""

from __future__ import annotations

import hashlib
import http.client
import io
import json
import math
import os
import random
import re
import ssl
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Collection, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, field
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from typing import Any, Protocol

from genesis import __version__
from genesis.errors import NotFoundError
from genesis.provider_errors import (  # noqa: F401 - re-exported
    PAUSING_HTTP_STATUSES,
    TRANSIENT_HTTP_STATUSES,
    provider_pause_reason,
)
from genesis.runtime import ProcessInvocation, ProcessResult, _plain
from genesis.schema_validation import SchemaDiagnostic
from genesis.schema_validation import validate_schema as _authoritative_validate_schema
from genesis.schema_validation import (
    validate_schema_details as _authoritative_validate_schema_details,
)

# Failures worth retrying: the request was well-formed but the provider could not
# serve it now. Anything else in 4xx describes the request itself, so repeating
# it only repeats the error (CON-001).
# 425 asks for a replay (RFC 8470); 520-524 are gateway failures in front of an
# origin (e.g. Cloudflare); 529 is a provider reporting itself overloaded.

DEFAULT_MAX_RETRIES = 3
# The most a provider response may carry. A chat completion is kilobytes; these
# bound memory against an endpoint that streams without end.
MAX_RESPONSE_BYTES = 32 * 1024 * 1024
MAX_ERROR_BODY_BYTES = 64 * 1024

BACKOFF_BASE_SECONDS = 1.0
BACKOFF_CAP_SECONDS = 60.0


def key_is_printable_ascii(key: str) -> bool:
    """Whether every character of ``key`` can sit in an Authorization header."""
    return all(0x21 <= ord(char) <= 0x7E for char in key)


def _retry_after_seconds(value: str | None, now: datetime | None = None) -> float | None:
    """Seconds a ``Retry-After`` header asks for, or ``None`` when unusable.

    The header is either delay-seconds or an HTTP date (RFC 9110 §10.2.3).
    """
    if value is None or not value.strip():
        return None
    text = value.strip()
    try:
        seconds = float(text)
    except ValueError:
        seconds = None
    if seconds is not None:
        # "nan" and "inf" parse as floats but ask for no usable wait; backing off
        # with jitter is safer than retrying at once or waiting the whole cap.
        return max(0.0, seconds) if math.isfinite(seconds) else None
    try:
        moment = parsedate_to_datetime(text)
    except (TypeError, ValueError, IndexError):
        return None
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=UTC)
    return max(0.0, (moment - (now or datetime.now(UTC))).total_seconds())


def retry_wait(
    retry_number: int,
    retry_after: str | None,
    *,
    base: float = BACKOFF_BASE_SECONDS,
    cap: float = BACKOFF_CAP_SECONDS,
    rng: random.Random | None = None,
) -> float:
    """How long to wait before retry ``retry_number`` (1-based).

    A provider's own ``Retry-After`` wins, capped. Otherwise exponential backoff
    with full jitter, so concurrent callers that failed together do not retry
    together. The jitter only moves *when* a request is sent; it never enters a
    prompt, a seed or a recorded answer, so it cannot change results.
    """
    requested = _retry_after_seconds(retry_after)
    if requested is not None:
        return min(cap, requested)
    ceiling = min(cap, base * 2 ** max(0, retry_number - 1))
    return (rng or random).uniform(0.0, ceiling)


@dataclass(frozen=True)
class ProviderRequest:
    model: str
    prompt: str
    parameters: dict[str, Any] = field(default_factory=dict)
    context_hash: str | None = None
    artifact_id: str | None = None
    process_id: str | None = None
    # Standing instructions sent as a system message, when a template declares
    # them; ``prompt`` is then the user message.
    system: str | None = None

    def content_digest(self) -> str:
        """Digest of what was sent: the prompt, plus the system message if any."""
        material = self.prompt if self.system is None else f"{self.system}\x1e{self.prompt}"
        return hashlib.sha256(material.encode()).hexdigest()


# ``[system]`` and ``[user]`` alone on a line split a template into messages.
_ROLE_MARKER = re.compile(r"^\[(system|user)\][ \t\r]*$", re.MULTILINE)
# ``{context.<path>}`` renders one part of the authorised context in place.
_CONTEXT_SLOT = re.compile(r"\{context\.([A-Za-z0-9_-]+(?:\.[A-Za-z0-9_-]+)*)\}")
# Every placeholder a template may carry, matched in one pass.
_PLACEHOLDER = re.compile(
    r"\{context\.([A-Za-z0-9_-]+(?:\.[A-Za-z0-9_-]+)*)\}|\{context\}|\{actor_ids\}|\{phase\}"
)


def _json_text(value: Any) -> str:
    """JSON a model can read: non-finite numbers as null rather than NaN.

    ``json.dumps`` emits bare ``NaN`` and ``Infinity``, which are not JSON, so a
    prompt that promised JSON carried something no strict parser accepts.
    """

    def finite(item: Any) -> Any:
        if isinstance(item, float) and (item != item or item in (float("inf"), float("-inf"))):
            return None
        if isinstance(item, Mapping):
            return {key: finite(entry) for key, entry in item.items()}
        if isinstance(item, list | tuple):
            return [finite(entry) for entry in item]
        return item

    return json.dumps(finite(value), sort_keys=True, default=str, ensure_ascii=False)


def split_prompt_roles(template: str) -> tuple[str | None, str]:
    """Split a template into ``(system, user)``; a template without markers is all user.

    Raises ``ValueError`` for text before the first marker, a repeated role, or
    no user section, so a malformed template never silently sends its
    instructions in the wrong message.
    """
    markers = list(_ROLE_MARKER.finditer(template))
    if not markers:
        return None, template
    if template[: markers[0].start()].strip():
        raise ValueError("PROMPT_TEMPLATE: text before the first [system] or [user] marker")
    sections: dict[str, str] = {}
    for index, marker in enumerate(markers):
        role = marker.group(1)
        if role in sections:
            raise ValueError(f"PROMPT_TEMPLATE: the [{role}] section is declared twice")
        end = markers[index + 1].start() if index + 1 < len(markers) else len(template)
        sections[role] = template[marker.end() : end].strip("\n")
    if "user" not in sections:
        raise ValueError("PROMPT_TEMPLATE: a template with role markers needs a [user] section")
    if not sections["user"].strip():
        # An empty user message is sent as an empty message: the instructions
        # sit in the system section and the model is asked nothing.
        raise ValueError("PROMPT_TEMPLATE: the [user] section is empty")
    return sections.get("system"), sections["user"]


# Provenance the engine attaches to the records a context carries. Every one is
# derived from the run id, and a protocol's run id is
# `<experiment>-<condition>-<replication>`, so a model shown them could read
# which experimental condition it is in. Removed from what a model is sent;
# study code, the stored record and the context digest are untouched.
MODEL_HIDDEN_FIELDS = frozenset(
    {
        "instance_id",
        "producer_event",
        "producer_process",
        "lineage",
        "invocation_id",
        "event_id",
        "run_id",
        "experiment_id",
        "schema_ref",
        "owner",
        "visibility",
        "lifecycle_scope",
    }
)
# The context namespaces the engine fills with such records. State is written by
# the study itself and is shown as the study wrote it.
ENGINE_NAMESPACES = ("inputs", "events", "exchanges")


def _without_provenance(value: Any) -> Any:
    if isinstance(value, Mapping):
        if "artifact_type" in value and "value" in value:
            return {
                k: _without_provenance(v) for k, v in value.items() if k not in MODEL_HIDDEN_FIELDS
            }
        return {
            k: (_grouped_inputs(v) if k == "inputs" else _without_provenance(v))
            for k, v in value.items()
            if k not in MODEL_HIDDEN_FIELDS
        }
    if isinstance(value, list | tuple):
        return [_without_provenance(item) for item in value]
    return value


def _grouped_inputs(inputs: Any) -> Any:
    """Input records grouped by type, in round order, without their instance-id keys."""
    if not isinstance(inputs, Mapping):
        return _without_provenance(inputs)
    grouped: dict[str, list[Any]] = {}
    for key in sorted(inputs, key=lambda k: (_phase_of(inputs[k]), str(k))):
        record = inputs[key]
        kind = str(record.get("artifact_type")) if isinstance(record, Mapping) else "record"
        grouped.setdefault(kind, []).append(_without_provenance(record))
    return grouped


def _phase_of(record: Any) -> float:
    phase = record.get("phase") if isinstance(record, Mapping) else None
    return float(phase) if isinstance(phase, int | float) and not isinstance(phase, bool) else -1.0


def model_view(context: Any) -> Any:
    """What a model is shown of its context: values, not the run's identity."""
    plain = _plain(context)
    if not isinstance(plain, dict):
        return plain
    view = dict(plain)
    for namespace in ENGINE_NAMESPACES:
        if namespace not in view:
            continue
        view[namespace] = (
            _grouped_inputs(view[namespace])
            if namespace == "inputs"
            else _without_provenance(view[namespace])
        )
    return view


def render_prompt(
    template: str, context: Any, actor_ids: Sequence[str], phase: Any
) -> tuple[str | None, str]:
    """Render a template into ``(system, user)`` messages.

    ``{context}`` is the whole authorised context as JSON, exactly as before;
    ``{context.<path>}`` is one part of it -- text as text, anything else as
    JSON -- so a template can lay out sections in its own order.
    """
    system, user = split_prompt_roles(template)
    context = _plain(context)
    whole = _json_text(context)

    def fill(text: str) -> str:
        def replace(match: re.Match[str]) -> str:
            placeholder = match.group(0)
            if placeholder == "{context}":
                return whole
            if placeholder == "{actor_ids}":
                return ", ".join(actor_ids)
            if placeholder == "{phase}":
                return str(phase)
            value: Any = context
            for part in match.group(1).split("."):
                value = value.get(part) if isinstance(value, Mapping) else None
            if isinstance(value, str):
                return value
            return _json_text(value)

        # One pass over the template. Substituting and then scanning the result
        # again rewrote placeholders that appeared inside a value: an actor's own
        # text containing {actor_ids} was replaced in the prompt, and one
        # containing {context} inlined the whole context where it stood.
        return _PLACEHOLDER.sub(replace, text)

    return (fill(system) if system is not None else None), fill(user)


@dataclass(frozen=True)
class ProviderResponse:
    text: str
    provider: str
    model: str
    request_id: str
    parsed: Any = None
    usage: dict[str, int] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ProviderCapabilities:
    structured_output: bool = True
    cancellation: bool = False
    token_estimation: bool = True
    streaming: bool = False


class ModelProvider(Protocol):
    def capabilities(self) -> ProviderCapabilities: ...
    def generate(self, request: ProviderRequest) -> ProviderResponse: ...
    def estimate_tokens(self, request: ProviderRequest) -> int: ...


class ProviderExecutor:
    """Adapt a provider response to the runtime result contract with trace metadata."""

    # Safe to run concurrently (CON-011): execution reads only the invocation and
    # this executor's fixed configuration, and all per-call state is local.
    concurrent_safe = True

    def __init__(
        self,
        provider: ModelProvider,
        *,
        model: str,
        prompt_template: str = "{context}",
        parameters: dict[str, Any] | None = None,
        output_schema: dict[str, Any] | None = None,
        output_schema_validator: Callable[[Any], list[SchemaDiagnostic]] | None = None,
        output_key: str = "response",
        mode: str = "generative",
        max_repairs: int = 1,
        cancel_event: threading.Event | None = None,
    ) -> None:
        self.provider = provider
        self.model = model
        self.prompt_template = prompt_template
        self.parameters = dict(parameters or {})
        self.output_schema = output_schema
        self.output_schema_validator = output_schema_validator
        self.output_key = output_key
        self.mode = mode
        self.max_repairs = max(0, int(max_repairs))
        self.cancel_event = cancel_event

    def _raise_if_cancelled(self) -> None:
        if self.cancel_event is not None and self.cancel_event.is_set():
            raise ValueError("PROVIDER_CANCELLED: provider call cancelled before execution")

    def _schema_validation(self, value: Any) -> tuple[list[str], list[str]]:
        """Messages for the repair prompt, and their text-free form for records.

        The prompt keeps the validator's own wording, which may quote the reply
        because the model that wrote it is the audience. The record must not:
        it outlives the purge of reply bodies, so it is composed from the
        schema, the keyword and a location whose reply-chosen segments are
        masked (#133).
        """
        if self.output_schema_validator is not None:
            diagnostics = self.output_schema_validator(value)
            return (
                [
                    f"{diagnostic.instance_pointer or 'root'}: {diagnostic.message}"
                    for diagnostic in diagnostics
                ],
                [
                    diagnostic.recorded_message
                    for diagnostic in diagnostics
                    if diagnostic.recorded_message
                ],
            )
        return _authoritative_validate_schema_details(self.output_schema or {}, value)

    def _estimated_cost(self, usage: Mapping[str, int]) -> float | None:
        """Estimate cost from usage and configured per-1k-token prices (AW-18).

        Output is priced as the larger of ``completion_tokens`` and
        ``total_tokens - prompt_tokens``. That charges a provider which reports
        hidden reasoning only in ``total_tokens`` (Gemini) for it, while a
        provider that already counts reasoning inside ``completion_tokens``
        (OpenAI) is not charged twice. A usage without ``total_tokens``, or one
        whose ``total_tokens`` is no larger than ``prompt_tokens +
        completion_tokens``, is priced from ``completion_tokens`` as before.
        """
        price_in = self.parameters.get("price_per_1k_input")
        price_out = self.parameters.get("price_per_1k_output")
        if not isinstance(price_in, int | float) or not isinstance(price_out, int | float):
            return None
        prompt_tokens = int(usage.get("prompt_tokens", 0))
        completion_tokens = int(usage.get("completion_tokens", 0))
        total_tokens = usage.get("total_tokens")
        output_tokens = completion_tokens
        if isinstance(total_tokens, int) and not isinstance(total_tokens, bool):
            output_tokens = max(output_tokens, total_tokens - prompt_tokens)
        return prompt_tokens / 1000 * float(price_in) + output_tokens / 1000 * float(price_out)

    @staticmethod
    def _total_usage(attempts: list[dict[str, Any]]) -> dict[str, int]:
        """Token usage across every attempt, including discarded repairs.

        A repaired invocation really did spend the failed attempts' tokens;
        reporting only the accepted response understates usage and cost by a
        factor of the attempt count.
        """
        total: dict[str, int] = {}
        for attempt in attempts:
            for key, value in (attempt.get("usage") or {}).items():
                if isinstance(value, int) and not isinstance(value, bool):
                    total[key] = total.get(key, 0) + value
        return total

    @staticmethod
    def _attempt_record(
        response: ProviderResponse,
        prompt_hash: str,
        validation_errors: list[str] | None = None,
    ) -> dict[str, Any]:
        """What one provider call cost and returned, including its retries.

        Transient failures the provider retried internally are part of what the
        attempt spent, so they are kept with it rather than dropped (CON-001).
        A refused reply also keeps its text-free validation messages, so the
        cause of a repair can be read after the reply bodies are purged (#133).
        """
        record: dict[str, Any] = {
            "request_id": response.request_id,
            "prompt_hash": prompt_hash,
            "usage": dict(response.usage),
            "raw_response": response.text,
            "parsed_response": response.parsed,
        }
        retries = response.metadata.get("retries")
        if retries:
            record["retries"] = [dict(item) for item in retries]
        if validation_errors:
            record["validation_errors"] = list(validation_errors)
        return record

    def _outputs(self, value: Any) -> dict[str, Any]:
        outputs = {self.output_key: value}
        if self.mode == "generative" and self.output_key != "response":
            outputs["response"] = value
        return outputs

    def execute(self, invocation: ProcessInvocation) -> ProcessResult:
        context_value = model_view(getattr(invocation.context, "data", invocation.context))
        system, prompt = render_prompt(
            self.prompt_template, context_value, invocation.actor_ids, invocation.phase
        )
        # Backstop for a field the view did not cover. Only a protocol-shaped
        # run id -- one containing the condition id -- names the condition, and
        # only such an id is distinctive enough to redact as a substring: a
        # short run id such as "r" would otherwise rewrite ordinary text.
        run_id = str(getattr(invocation, "run_id", "") or "")
        condition = getattr(invocation, "condition", None)
        condition_id = str(condition.get("id") or "") if isinstance(condition, Mapping) else ""
        if run_id and len(condition_id) >= 3 and condition_id in run_id:
            for secret in (run_id, condition_id):
                prompt = prompt.replace(secret, "[run]")
                system = system.replace(secret, "[run]") if system is not None else None
        request = ProviderRequest(
            model=self.model,
            prompt=prompt,
            parameters=self.parameters,
            context_hash=getattr(invocation.context, "content_hash", None),
            process_id=getattr(invocation, "process_id", None),
            system=system,
        )
        self._raise_if_cancelled()
        started = time.perf_counter()
        response = self.provider.generate(request)
        prompt_hash = request.content_digest()
        # Each attempt records the prompt that produced it and what it cost. A
        # repair sends a DIFFERENT prompt, so one prompt hash and the last
        # response's usage describe neither what was actually sent nor what was
        # actually spent.
        value = response.parsed if response.parsed is not None else response.text
        errors: list[str] = []
        recorded_errors: list[str] = []
        if self.output_schema is not None:
            errors, recorded_errors = self._schema_validation(value)
        provider_attempts = [
            self._attempt_record(response, prompt_hash, recorded_errors if errors else None)
        ]
        latency_ms = (time.perf_counter() - started) * 1000
        if self.output_schema is not None:
            repairs = 0
            while errors and repairs < self.max_repairs:
                self._raise_if_cancelled()
                repairs += 1
                repair_prompt = (
                    prompt
                    + "\n\nValidation errors in your previous response: "
                    + "; ".join(errors)
                    + "\nRespond again with a corrected JSON object."
                )
                request = ProviderRequest(
                    model=self.model,
                    prompt=repair_prompt,
                    system=system,
                    parameters=self.parameters,
                    context_hash=getattr(invocation.context, "content_hash", None),
                    process_id=getattr(invocation, "process_id", None),
                )
                response = self.provider.generate(request)
                value = response.parsed if response.parsed is not None else response.text
                errors, recorded_errors = self._schema_validation(value)
                # The same digest scheme as the first attempt, so every attempt's
                # recorded hash identifies what was actually sent, system
                # message included.
                provider_attempts.append(
                    self._attempt_record(
                        response,
                        request.content_digest(),
                        recorded_errors if errors else None,
                    )
                )
                # The accepted response came from the repair, so the invocation's
                # prompt hash must identify that request, not the discarded one.
                prompt_hash = request.content_digest()
            latency_ms = (time.perf_counter() - started) * 1000
            metadata: dict[str, Any] = {
                "mode": self.mode,
                "provider": response.provider,
                "model": response.model,
                "request_id": response.request_id,
                "prompt_hash": prompt_hash,
                "context_hash": request.context_hash,
                "parameters": dict(request.parameters),
                "usage": self._total_usage(provider_attempts),
                "final_usage": dict(response.usage),
                "provider_metadata": dict(response.metadata),
                "latency_ms": latency_ms,
                "repair_count": repairs,
                "schema_valid": not errors,
                "raw_response": response.text,
                "parsed_response": response.parsed,
                "provider_attempts": provider_attempts,
            }
            estimated = self._estimated_cost(metadata["usage"])
            if estimated is not None:
                metadata["estimated_cost"] = estimated
            if errors:
                metadata["code"] = "OUTPUT_VALIDATION_FAILED"
                metadata["validation_errors"] = errors
                return ProcessResult(
                    status="failed",
                    outputs=self._outputs(value),
                    metadata=metadata,
                )
            return ProcessResult(outputs=self._outputs(value), metadata=metadata)
        no_schema_metadata: dict[str, Any] = {
            "mode": self.mode,
            "provider": response.provider,
            "model": response.model,
            "request_id": response.request_id,
            "prompt_hash": prompt_hash,
            "context_hash": request.context_hash,
            "parameters": dict(request.parameters),
            "usage": self._total_usage(provider_attempts),
            "final_usage": dict(response.usage),
            "provider_metadata": dict(response.metadata),
            "latency_ms": latency_ms,
            "raw_response": response.text,
            "parsed_response": response.parsed,
            "provider_attempts": provider_attempts,
        }
        estimated = self._estimated_cost(no_schema_metadata["usage"])
        if estimated is not None:
            no_schema_metadata["estimated_cost"] = estimated
        return ProcessResult(outputs=self._outputs(value), metadata=no_schema_metadata)


class DeterministicMockProvider:
    provider = "deterministic-mock"

    def capabilities(self) -> ProviderCapabilities:
        return ProviderCapabilities()

    def estimate_tokens(self, request: ProviderRequest) -> int:
        return max(1, len(request.prompt.split()))

    def generate(self, request: ProviderRequest) -> ProviderResponse:
        described: dict[str, Any] = {
            "model": request.model,
            "prompt": request.prompt,
            "parameters": request.parameters,
        }
        if request.system is not None:
            described["system"] = request.system
        canonical = json.dumps(described, sort_keys=True, separators=(",", ":"))
        digest = hashlib.sha256(canonical.encode()).hexdigest()
        text = f"mock:{digest[:16]}"
        return ProviderResponse(
            text,
            self.provider,
            request.model,
            digest,
            parsed=text,
            usage={"prompt_tokens": self.estimate_tokens(request), "completion_tokens": 1},
        )


class AnswerPoolProvider:
    """Answer generative calls from a local pool instead of a paid provider.

    The two existing stand-ins cannot drive a study whose package has changed.
    ``DeterministicMockProvider`` returns a digest string, which fails any
    declared output schema. ``RecordedArtifactProvider`` replays one recorded
    artifact by id and refuses anything else -- correct for replay, but a
    changed package produces invocations it has never seen.

    This answers *any* invocation with a real recorded response of the right
    shape, chosen deterministically. Choice depends on ``context_hash``, so a
    policy change that alters what an actor sees produces a different answer:
    that is what makes "does the context actually reach the model" testable
    rather than assumed.

    It is not a model. Answers do not read the context they are keyed by, so a
    pooled run can show that machinery works under a changed package -- it
    cannot show that the change alters behaviour. It names itself in every
    response so a pooled run is never mistaken for evidence.
    """

    provider = "answer-pool"

    def __init__(
        self,
        pool: Mapping[str, Sequence[Any]],
        *,
        seed: int = 0,
        echo: Mapping[str, str] | None = None,
    ) -> None:
        self._pool = {str(key): list(value) for key, value in pool.items() if value}
        if not self._pool:
            raise ValueError("ANSWER_POOL: the pool is empty")
        self._seed = int(seed)
        # Fields to copy out of the prompt into the answer, declared as
        # single-capture patterns. Keeps the acting identity consistent without
        # putting any study's field names in the provider.
        self._echo: dict[str, re.Pattern[str]] = {}
        for name, pattern in (echo or {}).items():
            try:
                compiled = re.compile(pattern)
            except re.error as exc:
                raise ValueError(
                    f"ANSWER_POOL: echo pattern for '{name}' is invalid: {exc}"
                ) from exc
            if compiled.groups < 1:
                # The captured group is what gets copied. Without one, every
                # pooled answer raised instead of carrying the acting identity.
                raise ValueError(f"ANSWER_POOL: echo pattern for '{name}' needs a capture group")
            self._echo[str(name)] = compiled

    def capabilities(self) -> ProviderCapabilities:
        return ProviderCapabilities(structured_output=True, token_estimation=False)

    def estimate_tokens(self, request: ProviderRequest) -> int:
        return max(1, len(request.prompt.split()))

    def _choose(self, request: ProviderRequest) -> tuple[str, Any]:
        group = str(request.process_id or request.artifact_id or "")
        answers = self._pool.get(group)
        if answers is None:
            # An unknown process still gets an answer, drawn from the whole
            # pool, so a new process does not stop a pooled run dead.
            answers = [item for values in self._pool.values() for item in values]
            group = "*"
        parts = [str(self._seed), group, str(request.context_hash or ""), request.prompt]
        if request.system is not None:
            parts.append(request.system)
        key = "|".join(parts)
        digest = hashlib.sha256(key.encode()).hexdigest()
        return digest, answers[int(digest, 16) % len(answers)]

    def generate(self, request: ProviderRequest) -> ProviderResponse:
        digest, answer = self._choose(request)
        value = deepcopy(answer)
        if isinstance(value, dict):
            for name, pattern in self._echo.items():
                found = pattern.search(request.prompt)
                if found:
                    captured = found.group(1)
                    current = value.get(name)
                    # Match the recorded field's type where it is unambiguous,
                    # so an echoed phase stays an integer.
                    if isinstance(current, bool) or not isinstance(current, int):
                        value[name] = captured
                    else:
                        try:
                            value[name] = int(captured)
                        except ValueError:
                            value[name] = captured
        encoded = json.dumps(value, sort_keys=True, separators=(",", ":"))
        return ProviderResponse(
            encoded,
            self.provider,
            request.model,
            digest,
            parsed=value,
            usage={"prompt_tokens": self.estimate_tokens(request), "completion_tokens": 0},
            metadata={"answer_pool": True, "pool_seed": self._seed},
        )


_FENCE_OPEN = re.compile(r"```[ \t]*(?:json[ \t]*)?", re.IGNORECASE)


def _fenced_json_body(text: str) -> str | None:
    """The body of a reply that is exactly one Markdown code fence, else ``None``.

    A single fenced block is the whole reply: after stripping surrounding
    whitespace, its first line is three backticks with an optional ``json``
    info string (any case, spaces or tabs around it), its last line is exactly
    three backticks, and no line between them opens another fence. Recognising
    the fence here keeps ``text`` untouched for the caller to record as
    received.
    """
    lines = text.strip().splitlines()
    if len(lines) < 2 or not _FENCE_OPEN.fullmatch(lines[0]) or lines[-1] != "```":
        return None
    if any(line.startswith("```") for line in lines[1:-1]):
        return None
    return "\n".join(lines[1:-1])


def _transient_connection_error(exc: BaseException) -> bool:
    """Whether a connection-level failure could succeed if simply repeated.

    A certificate the client refuses will be refused again, so retrying it only
    delays the report. Timeouts, resets and refused connections can clear.
    """
    if isinstance(exc, http.client.InvalidURL):
        return False  # a malformed URL stays malformed
    reason = getattr(exc, "reason", exc)
    return not isinstance(reason, ssl.SSLCertVerificationError)


def _is_timeout(exc: BaseException) -> bool:
    """Whether a connection-level failure is a timeout.

    ``socket.timeout`` is a ``TimeoutError`` on Python 3.12, and urllib wraps
    it in a ``URLError``. The exception's text is never inspected: a message
    that happens to say "timed out" is not evidence that it did.
    """
    return isinstance(exc, TimeoutError) or isinstance(getattr(exc, "reason", None), TimeoutError)


def _after_retries(retries: Sequence[Mapping[str, Any]]) -> str:
    return f" after {len(retries)} retries" if retries else ""


_PROVIDER_ERROR_TOKEN = re.compile(r"^[A-Za-z][A-Za-z0-9_]{0,63}$")
# A ``details[].reason`` token carries its field name so the pause classifier
# can tell it from the same word in ``code``, ``type`` or ``status``.
_REASON_TOKEN_PREFIX = "details.reason="


def _provider_error_tokens(detail: str) -> list[str]:
    """The short error codes of a response body, labelled with their field.

    The response body often echoes the prompt, so only values of a fixed shape
    are kept, and only from ``code`` (when a string), ``type``, ``status`` and
    ``details[].reason``. Every other field, including the free-text
    ``message``, is dropped. Gemini's OpenAI-compatible endpoint wraps the error
    in a one-element list; an object body is read as before.
    """
    try:
        body = json.loads(detail)
    except json.JSONDecodeError:
        return []
    if isinstance(body, list):
        if len(body) != 1:
            return []
        body = body[0]
    error = body.get("error") if isinstance(body, dict) else None
    if not isinstance(error, dict):
        return []
    tokens: list[str] = []
    for key in ("code", "type", "status"):
        value = error.get(key)
        if isinstance(value, str) and _PROVIDER_ERROR_TOKEN.fullmatch(value):
            tokens.append(value)
    details = error.get("details")
    if isinstance(details, list):
        for entry in details:
            if not isinstance(entry, dict):
                continue
            reason = entry.get("reason")
            if isinstance(reason, str) and _PROVIDER_ERROR_TOKEN.fullmatch(reason):
                tokens.append(f"{_REASON_TOKEN_PREFIX}{reason}")
    return tokens


class _RefuseRedirects(urllib.request.HTTPRedirectHandler):
    """Following a redirect would send the Authorization header wherever it points."""

    def redirect_request(
        self, req: Any, fp: Any, code: int, msg: str, headers: Any, newurl: str
    ) -> None:
        target = urllib.parse.urlparse(newurl)
        raise ValueError(
            f"PROVIDER_REDIRECT: the endpoint redirected (HTTP {code}) to "
            f"{target.scheme}://{target.netloc}; update the profile's base_url instead"
        )


_OPENER = urllib.request.build_opener(_RefuseRedirects)


class OpenAICompatibleProvider:
    """Small adapter for providers implementing OpenAI Chat Completions."""

    provider = "openai-compatible"

    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        api_key_env: str,
        api_key: str | None = None,
        timeout: float = 60.0,
        cancel_event: threading.Event | None = None,
        max_retries: int | None = DEFAULT_MAX_RETRIES,
        backoff_base: float = BACKOFF_BASE_SECONDS,
        backoff_cap: float = BACKOFF_CAP_SECONDS,
        added_parameters: Collection[str] = (),
        parameter_fallbacks: Mapping[str, Any] | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key_env = api_key_env
        self.api_key = api_key
        self.timeout = timeout
        self.cancel_event = cancel_event
        self.max_retries = max(0, int(DEFAULT_MAX_RETRIES if max_retries is None else max_retries))
        # The request parameters GENESIS added itself, rather than the package or
        # profile declaring them. A 400 may drop these; an explicit setting is
        # never touched. Fixed at construction, so the executor stays
        # concurrent-safe.
        self.added_parameters = frozenset(added_parameters)
        # Fallback values, for a subset of ``added_parameters``, that replace a
        # parameter instead of dropping it on the generic-400 retry (for example
        # ``response_format`` degrading from ``json_schema`` to
        # ``{"type": "json_object"}``). Only an added key may have one: a
        # fallback must never touch an explicit setting. Copied at construction,
        # like ``added_parameters``, so later changes to the caller's mapping
        # cannot alter a request in flight.
        self.parameter_fallbacks = deepcopy(dict(parameter_fallbacks or {}))
        unknown_fallbacks = sorted(set(self.parameter_fallbacks) - self.added_parameters)
        if unknown_fallbacks:
            raise ValueError(
                "PROVIDER_PARAMETERS: a parameter fallback was given for "
                f"{', '.join(repr(key) for key in unknown_fallbacks)}, which is not in "
                "added_parameters; only a parameter GENESIS added may have a fallback"
            )
        self.backoff_base = float(backoff_base)
        self.backoff_cap = float(backoff_cap)
        # Unseeded on purpose: jitter decides only when a retry is sent.
        self._jitter = random.Random()

    def capabilities(self) -> ProviderCapabilities:
        return ProviderCapabilities(
            structured_output=True,
            token_estimation=True,
            cancellation=self.cancel_event is not None,
        )

    @staticmethod
    def _unsupported_parameter_fix(payload: dict[str, Any], detail: str) -> dict[str, Any] | None:
        """Strip parameters a model rejects (e.g. temperature, max_tokens).

        Newer OpenAI models reject ``max_tokens`` (use ``max_completion_tokens``)
        and some reject ``temperature``. When the provider answers with an
        unsupported-parameter error, rebuild the payload once without the
        offending parameters before surfacing the failure.
        """
        lowered = detail.lower()
        marker = (
            "unsupported_parameter" in lowered
            or "unsupported parameter" in lowered
            or "not supported with this model" in lowered
        )
        if not marker:
            return None
        fixed = dict(payload)
        changed = False
        if "'max_tokens'" in lowered or '"max_tokens"' in lowered:
            max_tokens = fixed.pop("max_tokens", None)
            if max_tokens is None:
                fixed.pop("max_completion_tokens", None)
            else:
                fixed["max_completion_tokens"] = max_tokens
            changed = True
        if "temperature" in lowered:
            fixed.pop("temperature", None)
            changed = True
        if "response_format" in lowered:
            fixed.pop("response_format", None)
            changed = True
        return fixed if changed else None

    def estimate_tokens(self, request: ProviderRequest) -> int:
        return max(1, len(request.prompt.split()))

    def _back_off(
        self, retries: list[dict[str, Any]], *, status: int | str, retry_after: str | None
    ) -> None:
        """Record a transient failure and wait before retrying it.

        The wait is cancellable: a researcher pausing or cancelling a run is not
        held behind a provider's ``Retry-After``.
        """
        number = len(retries) + 1
        wait = retry_wait(
            number, retry_after, base=self.backoff_base, cap=self.backoff_cap, rng=self._jitter
        )
        retries.append({"retry": number, "status": status, "wait_seconds": round(wait, 3)})
        if self.cancel_event is None:
            time.sleep(wait)
        elif self.cancel_event.wait(wait):
            raise ValueError("PROVIDER_CANCELLED: provider request aborted by researcher")

    def _open_cancellable(self, http_request: Any) -> tuple[bytes, int]:
        """Open the request, aborting the wait when the researcher cancels.

        The socket read runs on a daemon thread; the caller waits on a
        completion event and a cancellation event. On cancellation the
        request is treated as aborted immediately (the daemon thread is
        bounded by ``timeout`` and discards its result).
        """
        done = threading.Event()
        box: list[tuple[bytes, int] | Exception] = []

        def _open() -> None:
            try:
                with _OPENER.open(http_request, timeout=self.timeout) as response:
                    body = response.read(MAX_RESPONSE_BYTES + 1)
                    if len(body) > MAX_RESPONSE_BYTES:
                        # Read without a bound, a stalling or hostile endpoint
                        # could stream until memory ran out, with several calls
                        # in flight per run. timeout bounds each socket wait, not
                        # the bytes. A completion this size is not a completion.
                        raise ValueError(
                            "PROVIDER_RESPONSE: provider response exceeded "
                            f"{MAX_RESPONSE_BYTES} bytes"
                        )
                    box.append((body, getattr(response, "status", 200)))
            except urllib.error.HTTPError as exc:
                # Read the error body here, inside the cancellable wait. Read on
                # the caller's thread, a stalled body blocked past cancellation,
                # and a failed read escaped retry handling as a bare error.
                try:
                    # Only diagnostics and parameter repair read it, so it is
                    # truncated rather than refused; the slice that follows came
                    # after reading the whole body, which bounded nothing.
                    body = exc.read(MAX_ERROR_BODY_BYTES)
                except (OSError, http.client.HTTPException, ValueError):
                    body = b""
                finally:
                    exc.close()
                box.append(
                    urllib.error.HTTPError(
                        exc.filename or "", exc.code, exc.msg, exc.headers, io.BytesIO(body)
                    )
                )
            except Exception as exc:  # surfaced by the caller
                box.append(exc)
            finally:
                done.set()

        threading.Thread(target=_open, daemon=True).start()
        while not done.is_set():
            if self.cancel_event is not None and self.cancel_event.is_set():
                raise ValueError("PROVIDER_CANCELLED: provider request aborted by researcher")
            done.wait(timeout=0.05)
        result = box[0]
        if isinstance(result, Exception):
            raise result
        return result

    @classmethod
    def credential_available(cls, api_key: str | None, api_key_env: str) -> bool:
        """Whether a call could authenticate: a stored key, else the environment's."""
        return bool(api_key or os.environ.get(api_key_env))

    def generate(self, request: ProviderRequest) -> ProviderResponse:
        api_key = (self.api_key or os.environ.get(self.api_key_env) or "").strip()
        if not api_key:
            raise ValueError(
                f"PROVIDER_CREDENTIAL: credential unavailable; set {self.api_key_env} "
                "or store an api_key on the model profile"
            )
        if not key_is_printable_ascii(api_key):
            raise ValueError(
                f"PROVIDER_CREDENTIAL: the key from {self.api_key_env} or the model profile "
                "is not printable ASCII; paste it again"
            )
        messages = [{"role": "user", "content": request.prompt}]
        if request.system is not None:
            messages.insert(0, {"role": "system", "content": request.system})
        payload = {
            "model": request.model or self.model,
            "messages": messages,
            **request.parameters,
        }
        degraded_parameters: list[str] = []
        retries: list[dict[str, Any]] = []
        attempts = 0
        # The timeout wording is only for a call whose every attempt timed out;
        # one answer from the provider, however bad, is not a timeout.
        all_attempts_timed_out = True
        while True:
            body = json.dumps(payload, separators=(",", ":")).encode()
            http_request = urllib.request.Request(
                f"{self.base_url}/chat/completions",
                data=body,
                method="POST",
                headers={
                    "Accept": "application/json",
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                    # Cloudflare-fronted providers refuse urllib's default
                    # Python-urllib/3.x signature with 403 error 1010.
                    "User-Agent": f"GENESIS/{__version__}",
                },
            )
            try:
                raw, status = self._open_cancellable(http_request)
            except urllib.error.HTTPError as exc:
                all_attempts_timed_out = False
                try:
                    detail = exc.read().decode(errors="replace")[:2000]  # for parameter repair
                except (OSError, http.client.HTTPException, ValueError):
                    detail = ""
                if exc.code in TRANSIENT_HTTP_STATUSES and len(retries) < self.max_retries:
                    headers = exc.headers
                    self._back_off(
                        retries,
                        status=exc.code,
                        retry_after=headers.get("Retry-After") if headers is not None else None,
                    )
                    continue
                if attempts == 0:
                    fixed = self._unsupported_parameter_fix(payload, detail)
                    if fixed is not None:
                        # Only what this retry actually took away. Listing every
                        # known parameter absent from the new payload named ones
                        # that were never sent: a request with only max_tokens,
                        # rejected, was recorded as having had temperature
                        # stripped -- a false statement about how the run's model
                        # was called.
                        degraded_parameters = [
                            key
                            for key in (
                                "temperature",
                                "max_tokens",
                                "max_completion_tokens",
                                "response_format",
                            )
                            if key in payload and key not in fixed
                        ]
                        payload = fixed
                        attempts += 1
                        continue
                    # A provider that refuses the format GENESIS added -- Gemini
                    # answers a json_schema it cannot serve with a bare 400 --
                    # gets one retry without it. A parameter with a fallback is
                    # sent with that value instead of dropped, so the retry is
                    # exactly the body the caller would have sent with the
                    # fallback. An explicit response_format, a call already
                    # repaired above and every status but 400 are never touched
                    # here.
                    if exc.code == 400:
                        removed = sorted(key for key in self.added_parameters if key in payload)
                        if removed:
                            retried = dict(payload)
                            for key in removed:
                                if key in self.parameter_fallbacks:
                                    retried[key] = self.parameter_fallbacks[key]
                                else:
                                    retried.pop(key)
                            payload = retried
                            degraded_parameters = removed
                            attempts += 1
                            continue
                # The body often echoes the prompt, and nothing logs that body.
                # Keep only the short codes of the named fields; the free-text
                # message and every other field are dropped.
                tokens = _provider_error_tokens(detail)
                coded = f" {' '.join(tokens)}" if tokens else ""
                raise ValueError(
                    f"PROVIDER_HTTP: provider returned HTTP {exc.code}{coded}"
                    f"{_after_retries(retries)}"
                ) from exc
            # HTTPException covers responses broken mid-flight (IncompleteRead,
            # BadStatusLine), which are not OSErrors.
            except (urllib.error.URLError, http.client.HTTPException, TimeoutError, OSError) as exc:
                if not _is_timeout(exc):
                    all_attempts_timed_out = False
                if len(retries) < self.max_retries and _transient_connection_error(exc):
                    self._back_off(retries, status="unavailable", retry_after=None)
                    continue
                if all_attempts_timed_out:
                    # The retry count is written even when it is zero, and the
                    # wording carries no colon before the exception text so
                    # provider_pause_reason keeps all of it.
                    raise ValueError(
                        "PROVIDER_UNAVAILABLE: provider request timed out "
                        f"(timeout {self.timeout:g} seconds) after {len(retries)} retries: {exc}"
                    ) from exc
                raise ValueError(
                    f"PROVIDER_UNAVAILABLE: provider request failed{_after_retries(retries)}: {exc}"
                ) from exc
            if not 200 <= status < 300:
                raise ValueError(f"PROVIDER_HTTP: provider returned HTTP {status}")
            break
        try:
            result = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ValueError("PROVIDER_RESPONSE: provider returned invalid JSON") from exc
        try:
            choice = result["choices"][0]
            text = choice["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise ValueError("PROVIDER_RESPONSE: response has no chat completion choice") from exc
        if not isinstance(text, str):
            raise ValueError("PROVIDER_RESPONSE: completion content must be text")
        parsed: Any = text
        # A reply that is exactly one fenced block is read from its body, while
        # ``text`` below stays the reply as received. Anything else keeps the
        # existing rule: parse only when the reply itself starts with JSON.
        fenced = _fenced_json_body(text)
        candidate = fenced.strip() if fenced is not None else text.lstrip()
        if candidate.startswith(("{", "[")):
            try:
                parsed = json.loads(candidate)
            except json.JSONDecodeError:
                parsed = text  # plain-text completion; leave as-is
        usage = result.get("usage", {})
        if not isinstance(usage, dict):
            usage = {}
        return ProviderResponse(
            text=text,
            provider=self.provider,
            model=str(result.get("model", request.model or self.model)),
            request_id=str(result.get("id", "")),
            parsed=parsed,
            usage={key: int(value) for key, value in usage.items() if isinstance(value, int)},
            metadata={
                "base_url": self.base_url,
                **({"degraded_parameters": degraded_parameters} if degraded_parameters else {}),
                **({"retries": retries} if retries else {}),
            },
        )


class RecordedArtifactProvider:
    provider = "recorded-artifact"

    def capabilities(self) -> ProviderCapabilities:
        return ProviderCapabilities(structured_output=True, token_estimation=False)

    def __init__(self, artifacts: dict[str, Any]):
        self._artifacts = dict(artifacts)

    def estimate_tokens(self, request: ProviderRequest) -> int:
        return 0

    def generate(self, request: ProviderRequest) -> ProviderResponse:
        if not request.artifact_id:
            raise ValueError("recorded provider requires artifact_id")
        if request.artifact_id not in self._artifacts:
            raise NotFoundError(request.artifact_id)
        recorded = self._artifacts[request.artifact_id]
        if not isinstance(recorded, dict) or "payload" not in recorded or "hash" not in recorded:
            raise ValueError("recorded artifact requires payload and hash")
        value = recorded["payload"]
        encoded = json.dumps(value, sort_keys=True, separators=(",", ":"))
        digest = hashlib.sha256(encoded.encode()).hexdigest()
        if digest != recorded["hash"]:
            raise ValueError(f"artifact integrity failure: {request.artifact_id}")
        return ProviderResponse(
            encoded,
            self.provider,
            request.model,
            digest,
            parsed=value,
            metadata={"artifact_id": request.artifact_id, "recorded": True},
        )


def validate_schema(schema: dict[str, Any], value: Any, path: str = "root") -> list[str]:
    """Validate a value under Draft 2020-12, returning human-readable messages.

    Delegates to the authoritative package validator (SCH-001/002), so the same
    dialect and semantics back repair prompts, runtime enforcement and
    compile-time checks. ``path`` is accepted for API compatibility; messages
    carry full instance paths derived from the validator.
    """
    return _authoritative_validate_schema(schema, value)
