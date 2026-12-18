"""Intent check: does the drafted stage say what the researcher said?

Cross-layer validation asks whether declarations agree with each other, and
compilation asks whether they are well formed. Neither can ask the question that
actually decides whether a study measures what it claims to: does this
declaration follow from what the researcher asked for? That question is not
decidable, so it belongs to a reader rather than to a rule -- and to a reader
placed where the answer is still cheap to act on, which is the draft, before
approval writes an immutable version and downstream stages build on it.

Two verdicts are reported and nothing else:

``contradicted``
    The researcher said one thing and the declaration says another. This is the
    finding worth interrupting for, so it must be acknowledged before approval.

``unsupported``
    The declaration settles something consequential the conversation never
    determined. Often a reasonable default -- but a default asserted silently is
    indistinguishable, later, from a decision the researcher made. The patch
    already carries an ``assumptions`` vocabulary for exactly this, so the
    remedy is to record it there.

The reader is the same model that drafted the package, which is what a real
deployment looks like. That correlation is a real limit: a misreading shared by
drafter and reader survives both. It does not make the check worthless -- the
draft and the check are different tasks, and the check sees the researcher's own
words next to the declaration rather than generating from them -- but findings
are advisory evidence for a researcher, never a certificate.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from typing import Any

from .elicitation import _extract_json_object

VERDICTS = frozenset({"contradicted", "unsupported"})

ASSUMPTIONS_HEADING = "# What the draft records as assumptions"

ASSUMPTIONS_TASK_SENTENCE = (
    'A limitation the draft states under "What the draft records as assumptions" '
    "is not a silent omission when it is true: do not report a declaration as "
    "contradicted or unsupported for leaving out what such an assumption truly says "
    "the draft cannot express."
)

ASSUMPTIONS_CHECKED_SENTENCE = (
    "Check each assumption against the declarations as you check a declaration. An "
    "assumption that says the draft does something no declaration does, such as a "
    "rule supplied, performed or assumed outside the package, by the platform or at "
    "run time, is contradicted. So is an assumption that says something cannot be "
    "expressed when the draft expresses it, or expresses the same kind of thing for "
    "another case, such as a grouping on another field. Report it with the "
    "assumption's target as the declaration and the assumption, quoted, as draft_says."
)

MODEL_PROFILE_HEADING = "# The session's model profile"

MODEL_PROFILE_TASK_SENTENCE = (
    "A model bound to the session's model profile, as stated under \"The session's "
    'model profile", is not a choice the drafter made unsupported: do not report it '
    "as unsupported. A model or profile the researcher named that the draft does not "
    "bind is still reported as contradicted."
)

SYSTEM = (
    "You verify that a drafted study specification says what the researcher "
    "said. You are not an author and not a scientific reviewer: never judge "
    "whether a choice is good, only whether the declarations match the stated "
    "intent. Quote the researcher. Respond with ONLY a JSON object."
)

_TASK = """For each declaration under review, decide one of:

  "contradicted" - the researcher said something and the declaration says
                   otherwise. Quote the turn you are relying on.
  "unsupported"  - the declaration settles something consequential that the
                   turns never determined. It may be a reasonable default, but
                   it should be recorded as an assumption, not asserted.

Review every declaration under review before you answer, and report every
contradicted and every unsupported declaration in this one response, not only
the first you find. The researcher fixes them together, and a finding left for
a later preview costs them another round.

Then go the other way. Take each statement the researcher made in a turn of
the stage under review, one at a time, and check that the declarations under
review carry it. A field, a grouping, a condition or a value the researcher
stated that the draft leaves out, or carries only in part, is contradicted:
quote the statement, and give as the declaration the path of the section that
should carry it.

Report ONLY these two. Do not list declarations that match the turns. Do not
comment on mechanical detail the researcher would have no opinion about: field
ordering, naming style, schema shape, or the grammar a declaration is written
in. If nothing qualifies, return an empty list.

Return exactly:
{"findings": [{"verdict": "contradicted"|"unsupported",
               "declaration": "<path or id in the draft>",
               "researcher_said": "<short verbatim quote, or null>",
               "draft_says": "<what the declaration actually states>",
               "consequence": "<what happens at run time because of this>"}]}"""


def finding_id(finding: Mapping[str, Any]) -> str:
    """A stable id, so an acknowledgement survives regenerating the preview."""
    material = json.dumps(
        [
            str(finding.get("verdict", "")),
            str(finding.get("declaration", "")),
            str(finding.get("draft_says", "")),
            # The quote the finding rests on is part of what was acknowledged.
            # Without it, a finding re-grounded in a different sentence kept the
            # id of the one the researcher had already waved through, so the
            # new reasoning was never put to them.
            str(finding.get("researcher_said") or ""),
        ],
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(material.encode()).hexdigest()[:12]


def _assumption_lines(assumptions: Any) -> list[str]:
    """The well-formed assumptions, rendered one per line, in the order given.

    The check is advisory, so an assumption the draft somehow stores in an
    unusable shape is skipped rather than allowed to fail the preview.
    """
    if not isinstance(assumptions, Sequence) or isinstance(assumptions, (str, bytes)):
        return []
    lines: list[str] = []
    for item in assumptions:
        if not isinstance(item, Mapping):
            continue
        statement = item.get("statement")
        if not isinstance(statement, str) or not statement.strip():
            continue
        target = item.get("target")
        target_text = "" if target is None else str(target).strip()
        lines.append(f"- {target_text}: {statement.strip()}")
    return lines


def _model_profile_values(
    model_profile: Mapping[str, Any] | None,
) -> tuple[str, str, str] | None:
    """The profile's id, provider and model, when all three are usable strings.

    Anything else -- no mapping, a missing key, an empty value or a value of
    another type -- leaves the request exactly as it would be without one. Only
    these three fields are ever read, so no credential or endpoint of the stored
    profile can reach the request.
    """
    if not isinstance(model_profile, Mapping):
        return None
    profile_id = model_profile.get("id")
    provider = model_profile.get("provider")
    model = model_profile.get("model")
    if not isinstance(profile_id, str) or not profile_id:
        return None
    if not isinstance(provider, str) or not provider:
        return None
    if not isinstance(model, str) or not model:
        return None
    return profile_id, provider, model


def assemble_intent_request(
    turns: list[tuple[str, str]],
    stage_id: str,
    under_review: Mapping[str, str],
    upstream: Mapping[str, str],
    intent_check: str = "",
    assumptions: Sequence[Mapping[str, Any]] | None = None,
    *,
    model_profile: Mapping[str, Any] | None = None,
) -> str:
    """Compose the check prompt from the researcher's own words and the draft.

    ``turns`` is the whole conversation, not just this stage's: intent is
    cumulative, and the declaration that contradicts it is often in a different
    layer from the sentence that stated it. ``intent_check`` is the stage's own
    instruction for the reader, added as a section of its own; it is empty for
    every stage that asks nothing beyond the shared task, whose request must
    stay byte-identical to before.

    ``assumptions`` are the draft's own recorded assumptions. They are shown
    next to the declarations under review, and the task says that a true
    limitation stated there is not a silent omission but that each assumption is
    checked against the declarations and a false one reported as contradicted;
    without them the request is exactly what it was before.

    ``model_profile`` is the session's own profile (``id``, ``provider`` and
    ``model``), given for a stage that owns ``/models``. It is shown as the
    binding the drafter was offered, so the reader does not report a model bound
    to it as unsupported. When it is absent or malformed the request is exactly
    what it was before, and only the id, provider and model are rendered.
    """
    profile_values = _model_profile_values(model_profile)
    profile_section = ""
    if profile_values is not None:
        profile_id, provider, model = profile_values
        paragraph = (
            f"The researcher's session runs on model profile `{profile_id}` "
            f"(provider `{provider}`, model `{model}`). The models section's binding "
            "(endpoint_ref, provider and model) comes from this profile: the drafter "
            "was offered it as the default binding for every model the study declares, "
            "unless the researcher's turns name another model or profile."
        )
        profile_section = f"{MODEL_PROFILE_HEADING}\n\n{paragraph}\n\n"
    spoken = (
        "\n\n".join(
            f"### turn {index + 1} (stage: {turn_stage})\n{answer.strip()}"
            for index, (turn_stage, answer) in enumerate(turns)
            if answer and answer.strip()
        )
        or "(no researcher turns recorded)"
    )
    review = "\n".join(f"----- {name}\n{text}" for name, text in under_review.items()) or "(empty)"
    prior = "\n".join(f"----- {name}\n{text}" for name, text in upstream.items()) or "(none)"
    own = intent_check.strip()
    stage_section = f"# What this stage asks the check to compare\n\n{own}\n\n" if own else ""
    lines = _assumption_lines(assumptions)
    assumptions_section = f"{ASSUMPTIONS_HEADING}\n\n" + "\n".join(lines) + "\n\n" if lines else ""
    task = _TASK
    if lines:
        task = task.replace(
            "Return exactly:",
            f"{ASSUMPTIONS_TASK_SENTENCE}\n\n{ASSUMPTIONS_CHECKED_SENTENCE}\n\nReturn exactly:",
            1,
        )
    if profile_values is not None:
        task = task.replace(
            "Return exactly:",
            f"{MODEL_PROFILE_TASK_SENTENCE}\n\nReturn exactly:",
            1,
        )
    return (
        f"# What the researcher said, in their own words\n\n{spoken}\n\n"
        f"# Declarations under review (stage: {stage_id})\n\n{review}\n\n"
        f"{assumptions_section}"
        f"{profile_section}"
        f"# Declarations already approved in other layers\n\n{prior}\n\n"
        f"{stage_section}"
        f"# Your task\n\n{task}"
    )


def parse_intent_findings(text: str) -> list[dict[str, Any]]:
    """Read the findings object, dropping anything malformed.

    A check is advisory, so a garbled response costs the researcher nothing and
    must never fail the preview; the caller records it as unavailable instead.
    """
    payload = _extract_json_object(text)
    if not isinstance(payload, Mapping):
        raise ValueError("INTENT_CHECK: response is not a JSON object")
    raw = payload.get("findings")
    if not isinstance(raw, list):
        raise ValueError("INTENT_CHECK: response has no findings list")
    findings: list[dict[str, Any]] = []
    for item in raw:
        if not isinstance(item, Mapping):
            continue
        verdict = str(item.get("verdict", "")).strip().lower()
        declaration = str(item.get("declaration", "")).strip()
        if verdict not in VERDICTS or not declaration:
            continue
        said = item.get("researcher_said")
        finding = {
            "verdict": verdict,
            "declaration": declaration,
            "researcher_said": str(said) if said else None,
            "draft_says": str(item.get("draft_says", "")),
            "consequence": str(item.get("consequence", "")),
        }
        finding["id"] = finding_id(finding)
        findings.append(finding)
    # Contradictions first: they are the ones that block approval.
    findings.sort(key=lambda entry: (entry["verdict"] != "contradicted", entry["declaration"]))
    return findings


def blocking_findings(check: Mapping[str, Any] | None) -> list[dict[str, Any]]:
    """Contradictions the researcher has not acknowledged."""
    if not isinstance(check, Mapping):
        return []
    acknowledged = {str(item) for item in check.get("acknowledged", []) or ()}
    return [
        dict(finding)
        for finding in check.get("findings", []) or ()
        if isinstance(finding, Mapping)
        and finding.get("verdict") == "contradicted"
        and str(finding.get("id")) not in acknowledged
    ]
