"""Which provider failures should pause a run rather than fail it.

Kept free of other GENESIS imports: the runtime classifies an executor's
exception with it, and the provider client, which imports the runtime, shares
its status sets.
"""

from __future__ import annotations

import re
from typing import Any

TRANSIENT_HTTP_STATUSES = frozenset(
    {408, 425, 429, 500, 502, 503, 504, 520, 521, 522, 523, 524, 529}
)
# Provider responses that say the provider cannot serve the call right now -- no
# credit, a rejected or exhausted key, rate limiting or an outage that outlasted
# the retries -- as opposed to a request that is itself wrong (400, 404, 422).
PAUSING_HTTP_STATUSES = frozenset({401, 402, 403}) | TRANSIENT_HTTP_STATUSES
_PROVIDER_HTTP_STATUS = re.compile(r"^PROVIDER_HTTP: provider returned HTTP (\d{3})")
# Gemini refuses a wrong key with HTTP 400 and puts the reason in
# ``details[].reason``. Every other 400 is a fault in the request itself, so
# only that field reclassifies the call: the same word in ``code``, ``type``,
# ``status`` or the free-text ``message`` does not.
_REJECTED_KEY_REASON = re.compile(r"\bdetails\.reason=API_KEY_INVALID\b")
# The part of an error GENESIS composed itself, before the provider's own body:
# "PROVIDER_HTTP: provider returned HTTP 402 after 3 retries: <body>". The
# engine's own OUTPUT_VALIDATION_FAILED pause reason is composed the same way
# and carries no reply text, so it survives whole.
_OWN_WORDS = re.compile(
    r"^((?:PROVIDER_[A-Z_]+|OUTPUT_VALIDATION_FAILED): [^:]*?"
    r"(?: after \d+ retr(?:y|ies))?)(?::|$)"
)


def _own_words(message: str) -> str:
    """The error without the provider's response body.

    A provider routinely echoes the request it refused, so its body can carry
    the prompt. Everything after GENESIS's own prefix is dropped rather than
    truncated.
    """
    found = _OWN_WORDS.match(message)
    return (found.group(1) if found else message.split(":")[0])[:300]


def is_provider_cancellation(error: BaseException) -> bool:
    """Whether a call was aborted deliberately rather than failing.

    The pause and cancel paths both set the run's shared cancel event, and the
    in-flight provider call then raises ``PROVIDER_CANCELLED``. That is not a
    fault in the call: the researcher stopped it. Recorded as a failed attempt
    it made the run terminal, which is the opposite of what pressing Pause is
    for.
    """
    if str(error).startswith("PROVIDER_CANCELLED"):
        return True
    cause = error.__cause__
    return (
        isinstance(cause, BaseException) and cause is not error and is_provider_cancellation(cause)
    )


def provider_pause_reason(error: BaseException) -> dict[str, Any] | None:
    """Why a failed call should pause its run rather than fail it, or ``None``.

    Running out of credit, a key that has gone missing, or a provider outage
    longer than the retries is not a fault in the study: the run can continue
    once the provider can serve it. A failed run cannot be resumed, so treating
    these as failures lost the run.

    The reason is persisted on the run and returned by the API, so it carries
    only what GENESIS itself wrote and the short codes GENESIS's own parser
    kept, never the body. Truncating the provider's body bounded its length,
    not its content, and a provider that echoes the offending request echoes
    the prompt with it: a 402 body put the authorized context into
    ``executions[].paused_by``. The body stays on the chained exception, where
    the trace policy governs it.
    """
    message = str(error)
    if message.startswith("PROVIDER_CREDENTIAL"):
        return {"kind": "provider_credential", "status": None, "error": _own_words(message)}
    if message.startswith("PROVIDER_UNAVAILABLE"):
        return {"kind": "provider_unavailable", "status": None, "error": _own_words(message)}
    found = _PROVIDER_HTTP_STATUS.match(message)
    if found:
        status = int(found.group(1))
        if status in PAUSING_HTTP_STATUSES:
            kind = {401: "provider_auth", 402: "provider_credit", 403: "provider_auth"}.get(
                status, "provider_unavailable" if status != 429 else "provider_rate_limit"
            )
            return {"kind": kind, "status": status, "error": _own_words(message)}
        if status == 400 and _REJECTED_KEY_REASON.search(message):
            # A key the provider rejected is not a fault in the study, whatever
            # status the provider chose for it (Gemini uses 400).
            return {"kind": "provider_auth", "status": 400, "error": _own_words(message)}
    cause = error.__cause__
    if isinstance(cause, BaseException) and cause is not error:
        return provider_pause_reason(cause) if str(cause).startswith("PROVIDER_") else None
    return None
