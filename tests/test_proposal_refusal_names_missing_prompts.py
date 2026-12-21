"""Issue #453: an agent proposal's missing-prompt refusal says why and what to propose.

Finding BJ of the 2026-12-19 recheck: an agent proposal that replaced
``/openness/processes`` lost the prompts the pending guided draft carried,
because a proposal is previewed against the stored specification. The
preview's ``REF_PROMPT`` said only "prompt '<id>' is not present in prompts/".

In an agent session, at a stage that owns ``/prompts``, the preview extends
that message: it keeps the compiler's text as its start and adds that a
proposal starts from the stored specification, not from the pending guided
draft, and names the ``/prompts/<id>`` path to propose. Every other entry,
the guided preview and ``compile_study`` stay as they were.

The tests reach the slice only through ``start_elicitation``,
``change_elicitation_mode``, ``record_elicitation_statement``,
``propose_elicitation_edit``, ``preview_elicitation_stage`` (through the
guided draft helper) and ``compile_study``. Every test is offline: the
provider is scripted and the intent check is off.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pytest

from genesis.compiler import ValidationIssue
from genesis.service import GenesisService
from tests.test_agent_edits_through_session import (
    SPEC_ID,
    _drive_to,
    _start_agent,
    _start_guided,
    service,  # noqa: F401  (the offline service fixture)
)
from tests.test_compiler_refuses_declarations_nothing_reads import _package, _with_generative
from tests.test_elicitation_approval import STAGE_PATCHES
from tests.test_session_continues_across_modes import (
    _agent_propose,
    _guided_approve,
    _guided_draft,
    _to_agent,
)

LISTS = ("errors", "compile_errors", "compile_warnings")
BASE_SENTENCE = "a proposal starts from the stored specification, not from the pending guided draft"
PROMPT_TEXT = "Write a short post about {context}."


def _generative(process_id: str, prompt_id: str) -> dict[str, Any]:
    return {
        "id": process_id,
        "executor": {"mode": "generative", "model_profile": "m"},
        "context_policy": "public",
        "prompt_ref": prompt_id,
        "openness_rationale": "The post is open-ended.",
        "closure_rationale": "The post is stored as a note.",
        "outputs": [{"artifact_type": "note", "schema_ref": "post-schema"}],
    }


def _processes(*pairs: tuple[str, str]) -> list[dict[str, Any]]:
    return [
        {
            "op": "replace",
            "path": "/openness/processes",
            "value": [_generative(process_id, prompt_id) for process_id, prompt_id in pairs],
        }
    ]


def _prompt_op(prompt_id: str) -> dict[str, Any]:
    return {"op": "add", "path": f"/prompts/{prompt_id}", "value": PROMPT_TEXT}


def _missing(prompt_id: str) -> str:
    return f"prompt '{prompt_id}' is not present in prompts/"


def _wrong_format(prompt_id: str) -> str:
    return (
        f"prompt '{prompt_id}' must be prompts/{prompt_id}.txt: prompts are plain-text "
        f"templates (found prompts/{prompt_id}.yaml)"
    )


def _normalized(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def _validation(view: dict[str, Any]) -> dict[str, Any]:
    preview = view.get("pending_preview") or view
    return dict(preview["validation"])


def _ref_prompt(validation: dict[str, Any], name: str, process_id: str) -> list[dict[str, Any]]:
    return [
        entry
        for entry in validation.get(name) or []
        if entry["code"] == "REF_PROMPT"
        and entry["path"]
        in {
            f"/openness/processes/{process_id}/prompt_ref",
            f"openness.processes.{process_id}.prompt_ref",
        }
    ]


def _identity(validation: dict[str, Any]) -> dict[str, list[tuple[str, str, str]]]:
    return {
        name: [
            (entry["code"], entry["path"], entry["source_file"])
            for entry in validation.get(name) or []
        ]
        for name in LISTS
    }


def _assert_explained(validation: dict[str, Any], process_id: str, prompt_id: str) -> None:
    """Criterion 1: each REF_PROMPT entry for the process carries the added text."""
    counts = {name: len(_ref_prompt(validation, name, process_id)) for name in LISTS}
    assert counts["errors"] == 1, counts
    assert counts["compile_errors"] == 1, counts
    for name in LISTS:
        for entry in _ref_prompt(validation, name, process_id):
            message = entry["message"]
            assert message.startswith(_missing(prompt_id)), (name, message)
            normalized = _normalized(message)
            assert BASE_SENTENCE in normalized, (name, message)
            assert f"propose the prompt at /prompts/{prompt_id}" in normalized, (name, message)


def _agent_at_openness(service: GenesisService) -> str:  # noqa: F811
    session_id = _start_agent(service)
    _drive_to(service, session_id, "openness")
    return session_id


def _guided_at_openness(service: GenesisService) -> str:  # noqa: F811
    session_id = _start_guided(service)
    _guided_approve(service, session_id)
    assert service.get_elicitation(session_id)["current_stage"] == "openness"
    return session_id


# What 254d180 reports for one generative process ``g`` naming ``write-post``,
# with the prompt missing (or, for the wrong-format case, present as .yaml).
COMPILE_IDENTITY_WITH_REF_PROMPT = [
    ("REF_MODEL_PROFILE", "openness.processes.g.executor.model_profile", "openness.yaml"),
    ("REF_PROMPT", "openness.processes.g.prompt_ref", "openness.yaml"),
    ("REF_SCHEMA", "openness.processes.g.outputs", "openness.yaml"),
    ("OUTPUT_SCHEMA_MISSING", "openness.processes.g.outputs", "openness.yaml"),
]
IDENTITY_WITH_REF_PROMPT = {
    "errors": [("REF_PROMPT", "/openness/processes/g/prompt_ref", "openness.yaml")],
    "compile_errors": COMPILE_IDENTITY_WITH_REF_PROMPT,
    # The model-profile and schema faults name a later stage's dependency, so the
    # mark defers them and leaves only the blocking REF_PROMPT in compile_warnings.
    "compile_warnings": [e for e in COMPILE_IDENTITY_WITH_REF_PROMPT if e[0] == "REF_PROMPT"],
}
IDENTITY_WITHOUT_REF_PROMPT = {
    "errors": [],
    "compile_errors": [e for e in COMPILE_IDENTITY_WITH_REF_PROMPT if e[0] != "REF_PROMPT"],
    "compile_warnings": [],
}
OTHER_MESSAGES = {
    "REF_MODEL_PROFILE": "unknown model profile 'm'",
    "REF_SCHEMA": "unknown output schema 'post-schema'",
    "OUTPUT_SCHEMA_MISSING": (
        "generative output schema 'post-schema' has no usable schema file; "
        "structured-output validation cannot apply to this process"
    ),
}


def _assert_others_unchanged(validation: dict[str, Any]) -> None:
    for name in LISTS:
        for entry in validation.get(name) or []:
            if entry["code"] != "REF_PROMPT":
                assert entry["message"] == OTHER_MESSAGES[entry["code"]], (name, entry)


# --- 1. The message -----------------------------------------------------------------


def test_agent_preview_explains_a_missing_prompt(service: GenesisService) -> None:  # noqa: F811
    session_id = _agent_at_openness(service)
    validation = _validation(_agent_propose(service, session_id, _processes(("g", "write-post"))))
    _assert_explained(validation, "g", "write-post")
    assert _identity(validation) == IDENTITY_WITH_REF_PROMPT


# --- 2. The reproduced case: guided draft, change to agent, proposal ------------------


def test_proposal_after_a_guided_draft_explains_the_dropped_prompt(
    service: GenesisService,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session_id = _guided_at_openness(service)
    operations = [*_processes(("g", "write-post")), _prompt_op("write-post")]
    monkeypatch.setitem(STAGE_PATCHES, "openness", operations)
    guided = _validation(_guided_draft(service, session_id))
    assert _ref_prompt(guided, "errors", "g") == []
    assert _ref_prompt(guided, "compile_errors", "g") == []

    _to_agent(service, session_id)
    validation = _validation(_agent_propose(service, session_id, _processes(("g", "write-post"))))
    _assert_explained(validation, "g", "write-post")
    assert _identity(validation) == IDENTITY_WITH_REF_PROMPT


# --- 3. Each refusal names its own prompt ---------------------------------------------


def test_each_missing_prompt_is_named_in_its_own_entry(service: GenesisService) -> None:  # noqa: F811
    session_id = _agent_at_openness(service)
    view = _agent_propose(
        service, session_id, _processes(("first", "first-prompt"), ("second", "second-prompt"))
    )
    validation = _validation(view)
    _assert_explained(validation, "first", "first-prompt")
    _assert_explained(validation, "second", "second-prompt")
    for name in LISTS:
        for entry in _ref_prompt(validation, name, "first"):
            assert "/prompts/second-prompt" not in entry["message"], (name, entry)
        for entry in _ref_prompt(validation, name, "second"):
            assert "/prompts/first-prompt" not in entry["message"], (name, entry)


# --- 4. Proposing the prompt resolves the refusal (pin) -------------------------------


def test_proposal_with_the_prompt_has_no_ref_prompt(service: GenesisService) -> None:  # noqa: F811
    session_id = _agent_at_openness(service)
    operations = [*_processes(("g", "write-post")), _prompt_op("write-post")]
    validation = _validation(_agent_propose(service, session_id, operations))
    for name in LISTS:
        assert [e for e in validation.get(name) or [] if e["code"] == "REF_PROMPT"] == [], name
    assert _identity(validation) == IDENTITY_WITHOUT_REF_PROMPT
    _assert_others_unchanged(validation)


# --- 5. The guided preview is unchanged (pin) -----------------------------------------


def test_guided_preview_keeps_the_bare_message(
    service: GenesisService,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session_id = _guided_at_openness(service)
    monkeypatch.setitem(STAGE_PATCHES, "openness", _processes(("g", "write-post")))
    validation = _validation(_guided_draft(service, session_id))
    assert _identity(validation) == IDENTITY_WITH_REF_PROMPT
    for name in LISTS:
        for entry in _ref_prompt(validation, name, "g"):
            assert entry["message"] == _missing("write-post"), (name, entry)
    _assert_others_unchanged(validation)


# --- 6. A wrong-format prompt and other codes are unchanged (pin) ---------------------


def test_wrong_format_prompt_keeps_its_message_in_an_agent_session(
    service: GenesisService,  # noqa: F811
) -> None:
    session_id = _agent_at_openness(service)
    prompts = service._specification_dir(SPEC_ID) / "prompts"
    prompts.mkdir(exist_ok=True)
    (prompts / "write-post.yaml").write_text(PROMPT_TEXT)
    validation = _validation(_agent_propose(service, session_id, _processes(("g", "write-post"))))
    assert _identity(validation) == IDENTITY_WITH_REF_PROMPT
    for name in LISTS:
        for entry in _ref_prompt(validation, name, "g"):
            assert entry["message"] == _wrong_format("write-post"), (name, entry)
    _assert_others_unchanged(validation)


def test_other_codes_keep_their_messages_in_an_agent_session(
    service: GenesisService,  # noqa: F811
) -> None:
    session_id = _agent_at_openness(service)
    validation = _validation(_agent_propose(service, session_id, _processes(("g", "write-post"))))
    _assert_others_unchanged(validation)


# --- 7. Same entries, same order, same identity (pin) ---------------------------------


@pytest.mark.parametrize("mode", ["agent", "guided"])
def test_entries_keep_their_identity_and_order(
    service: GenesisService,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
) -> None:
    operations = _processes(("g", "write-post"))
    if mode == "agent":
        session_id = _agent_at_openness(service)
        validation = _validation(_agent_propose(service, session_id, operations))
    else:
        session_id = _guided_at_openness(service)
        monkeypatch.setitem(STAGE_PATCHES, "openness", operations)
        validation = _validation(_guided_draft(service, session_id))
    assert _identity(validation) == IDENTITY_WITH_REF_PROMPT


def test_two_missing_prompts_keep_their_identity_and_order(
    service: GenesisService,  # noqa: F811
) -> None:
    session_id = _agent_at_openness(service)
    view = _agent_propose(
        service, session_id, _processes(("first", "first-prompt"), ("second", "second-prompt"))
    )
    identity = _identity(_validation(view))
    assert identity["errors"] == [
        ("REF_PROMPT", "/openness/processes/first/prompt_ref", "openness.yaml"),
        ("REF_PROMPT", "/openness/processes/second/prompt_ref", "openness.yaml"),
    ]
    assert [code for code, _path, _file in identity["compile_errors"]].count("REF_PROMPT") == 2
    assert identity["compile_warnings"] == [
        ("REF_PROMPT", "openness.processes.first.prompt_ref", "openness.yaml"),
        ("REF_PROMPT", "openness.processes.second.prompt_ref", "openness.yaml"),
    ]


# --- 8. compile_study keeps the compiler's message (pin) ------------------------------


def test_compile_study_keeps_the_bare_ref_prompt_message(
    service: GenesisService,  # noqa: F811
) -> None:
    source = _package(Path(service.workspace), _with_generative)
    with pytest.raises(ValidationIssue) as raised:
        service.compile_study(source, Path(service.workspace) / "build")
    messages = [issue.message for issue in raised.value.issues if issue.code == "REF_PROMPT"]
    assert messages == [_missing("write-post")]
