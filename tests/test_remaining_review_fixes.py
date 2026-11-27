"""The lower-impact findings of the 2026-11-06 review, each pinned before its fix.

- E5: a failed redraft in review mode recorded its attempts, and the rollback
  then restored a snapshot that erased them, so the retry UI lost the errors.
- E6: a mechanism binding on a construct-to-construct relation was refused as
  naming an unknown process, though it adds no edge and names none.
- E7: a precedence edge from a process to itself was reported as executed
  while it changes nothing, and a lagged edge on a pair openness already orders
  silently turned that declared dependency into a delayed one.
- E8: previewing wrote the session's pending preview after a model call,
  over whatever an approval or acknowledgement wrote meanwhile.
- E9: readback dropped every key ending in "origin", including the
  initialization's, which states what the package does.
"""

from __future__ import annotations

from typing import Any

import pytest

from genesis.readback import _without_intent
from genesis.service import GenesisService
from genesis.theory_execution import compile_theory_execution
from tests.test_elicitation_approval import _answer, service  # noqa: F401


def _drafted(genesis: GenesisService) -> str:
    session = genesis.start_elicitation(
        {
            "specification_id": "stage-study",
            "workflow_id": "three-layer-study",
            "model_profile_id": "assistant",
            "researcher_id": "researcher",
        }
    )
    session_id = str(session["session_id"])
    _answer(genesis, session_id)
    genesis.draft_elicitation(session_id)
    genesis.preview_elicitation_stage(session_id)
    return session_id


def test_a_failed_redraft_keeps_its_diagnostics(
    service: GenesisService,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session_id = _drafted(service)
    turns_before = len(service.get_elicitation(session_id)["turns"])
    attempts = [{"attempt": 1, "errors": ["missing field 'title'"]}]

    def fails(target: str) -> Any:
        service._elicitation_store.put_assistant_attempts(target, attempts)
        raise ValueError("ASSISTANT_OUTPUT_INVALID: the draft failed validation")

    monkeypatch.setattr(service, "draft_elicitation", fails)
    with pytest.raises(ValueError, match="ASSISTANT_OUTPUT_INVALID"):
        service.submit_elicitation_message(session_id, "Please change the title.")
    session = service.get_elicitation(session_id)
    # The answer is rolled back, so a retry records it once ...
    assert len(session["turns"]) == turns_before
    # ... but what went wrong is kept for the researcher to see.
    assert session["last_assistant_attempts"] == attempts


def test_a_preview_does_not_overwrite_what_changed_while_it_ran(
    service: GenesisService,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session_id = _drafted(service)
    concurrent = {"marker": "written by an approval while the preview was running"}
    original = service._intent_check

    def meanwhile(*args: Any, **kwargs: Any) -> Any:
        service._elicitation_store.put_pending_preview(session_id, concurrent)
        return original(*args, **kwargs)

    monkeypatch.setattr(service, "_intent_check", meanwhile)
    with pytest.raises(ValueError, match="^ELICITATION_STATE_CONFLICT"):
        service.preview_elicitation_stage(session_id)
    assert service.get_elicitation(session_id)["pending_preview"] == concurrent


THEORY_PROCESSES = {"publish", "settle"}


def _plan(execution: dict[str, Any], **relation: Any) -> Any:
    return compile_theory_execution(
        {
            "relations": [
                # The compiled form: field names, not the YAML aliases from/to.
                {
                    "id": "r1",
                    "source": "trust",
                    "target": "adoption",
                    **relation,
                    "execution": execution,
                }
            ]
        },
        known_processes=THEORY_PROCESSES,
        known_mechanisms={"m1"},
        existing_dependencies={"settle": ["publish"]},
    )


def test_a_mechanism_binding_between_constructs_names_no_process() -> None:
    plan = _plan({"kind": "mechanism_binding", "mechanism": "m1"})
    assert plan.valid, [issue.code for issue in plan.issues]
    assert plan.mechanism_bindings == [("r1", "m1", "")]
    # A process it does name must still exist.
    named = _plan({"kind": "mechanism_binding", "mechanism": "m1", "consumer_process": "nope"})
    assert {issue.code for issue in named.issues} == {"THEORY_PROCESS_UNKNOWN"}
    # A target that is a process is still checked as one.
    targeted = _plan({"kind": "mechanism_binding", "mechanism": "m1"}, target="settle")
    assert targeted.mechanism_bindings == [("r1", "m1", "settle")]


def test_a_precedence_from_a_process_to_itself_is_refused() -> None:
    plan = _plan(
        {
            "kind": "precedence",
            "producer_process": "publish",
            "consumer_process": "publish",
            "lag_rounds": 2,
        }
    )
    assert "THEORY_PRECEDENCE_SELF" in {issue.code for issue in plan.issues}
    assert plan.precedence_edges == [] and "r1" not in plan.resolved


def test_a_lagged_precedence_may_not_rewrite_a_declared_dependency() -> None:
    plan = _plan(
        {
            "kind": "precedence",
            "producer_process": "publish",
            "consumer_process": "settle",
            "lag_rounds": 1,
        }
    )
    assert "THEORY_DEPENDENCY_CONFLICT" in {issue.code for issue in plan.issues}
    assert plan.precedence_edges == []


def test_readback_keeps_an_origin_that_states_what_the_package_does() -> None:
    build = {
        "initialization.json": {"origin": "researcher-constructed", "mode": "empirical"},
        "domain": {
            "attributes": [{"id": "a", "origin": {"origin": "imported", "evidence_refs": ["e1"]}}]
        },
        "processes": [{"id": "p", "openness_rationale": "why", "trigger": {"phase": 1}}],
    }
    shown = _without_intent(build)
    assert shown["initialization.json"] == {"origin": "researcher-constructed", "mode": "empirical"}
    # Provenance records and stated reasons are still withheld from the reader.
    assert shown["domain"]["attributes"] == [{"id": "a"}]
    assert shown["processes"] == [{"id": "p", "trigger": {"phase": 1}}]
