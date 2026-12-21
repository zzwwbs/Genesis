"""Issue #365: an agent session binds a process to declared package code and completes.

In an agent session, the openness stage accepts a ``computational`` or
``stochastic`` process whose ``package:<module>:<function>`` reference an entry
of the candidate's ``code/declarations.yaml`` binds, by the compiler's own rule
(``_declared_package_bindings``). Every other study-code executor is still
refused, with an agent-session message, and a guided session refuses exactly
what it refuses today.

The tests reach the slice only through the entry points the Issue names:

- ``guided_needs_study_code_issues(directory, workflow=..., stage=...,
  agent_session=...)`` on small package directories (criteria 1 to 4), compared
  with ``genesis.compiler._declared_package_bindings`` (criterion 3);
- ``record_elicitation_statement``, ``propose_elicitation_edit``,
  ``preview_elicitation_stage``, ``draft_elicitation``,
  ``reopen_elicitation_stage`` and ``approve_elicitation_stage`` (criteria 5
  and 6);
- ``compile_study``, ``_process_code_labels``, ``get_specification`` and
  ``get_package_snapshot`` (criteria 7 and 8);
- ``docs/GENESIS_Architecture.md`` §5.1, read as text (criterion 9).

The keyword and the agent-session message are reached only inside the tests,
so the file collects before the slice's code exists. Every test is offline: the
intent check is off (``GENESIS_INTENT_CHECK=0``) and the provider is scripted.
"""

from __future__ import annotations

import copy
import json
import re
from pathlib import Path
from typing import Any

import pytest
import yaml

from genesis.service import GenesisService
from tests.private_documents import read_private
from tests.test_agent_code_proposals_previewed import (
    RULES,
    _code,
    _declaration,
    _declarations_text,
)
from tests.test_agent_edits_through_session import (
    AGENT,
    RESEARCHER,
    SPEC_ID,
    STAGE_ORDER,
    AgentScriptedProvider,
    _drive_to,
    _proposal,
    _spec_state,
    _start_agent,
    _start_guided,
    _store_bytes,
    _stored,
    service,  # noqa: F401  (the offline service fixture)
)
from tests.test_elicitation_approval import STAGE_PATCHES

REPO = Path(__file__).resolve().parent.parent
WORKFLOWS = REPO / "workflows"
ARCHITECTURE = REPO / "docs" / "GENESIS_Architecture.md"

GUIDED = "GUIDED_NEEDS_STUDY_CODE"
INVALID = "SPECIFICATION_INVALID"
_OMITTED = object()

# --- today's reasons and messages -------------------------------------------------

COMPUTATIONAL_REASON = (
    "its computational executor names an entry point in study code (parameters.entry_point)"
)
STOCHASTIC_REASON = "its stochastic executor names a function in study code (parameters.function)"
MARKED_REASON = (
    "its deterministic executor is marked supplied_at_run_time, and the guided "
    "path supplies no executor at run time"
)
OUTPUTS_REASON = "its unmarked deterministic executor produces nothing for the declared outputs"
EFFECTS_REASON = (
    "its unmarked deterministic executor produces nothing for the declared state effects"
)
BOTH_REASON = (
    "its unmarked deterministic executor produces nothing for the declared outputs "
    "and state effects"
)


def _today(process_id: str, reason: str) -> str:
    """Today's guided message, byte for byte."""
    return (
        f"process '{process_id}' cannot be built by the guided path: {reason}; "
        "the guided path cannot build it without study code. Build this study through "
        "the agent path (Part 1 of the README), where the study code can be written "
        "and bound."
    )


def _agent_remedy() -> str:
    """The agent remedy, whose wording #449 left to its Developer.

    It keeps this file's subject, what binds a code process in an agent
    session, and since #449 also states what a bound declaration states
    (``tests/test_openness_text_states_operation_shape.py`` pins that).
    """
    from genesis.elicitation import _AGENT_NEEDS_STUDY_CODE_REMEDY

    remedy = str(_AGENT_NEEDS_STUDY_CODE_REMEDY)
    assert remedy.startswith(
        "In an agent session, a computational or stochastic process is built from a "
        "package:<module>:<function> reference that an entry of code/declarations.yaml "
        "binds"
    ), remedy
    assert "evidence_refs" in remedy, remedy
    return remedy


def _agent(process_id: str, reason: str) -> str:
    """Criterion 4's agent-session message, byte for byte: its frame and the remedy."""
    return (
        f"process '{process_id}' is not bound to declared package code: {reason}. {_agent_remedy()}"
    )


def _factor_sentence(*factors: str) -> str:
    """Today's factor-naming sentence (``_guided_factor_names``)."""
    quoted = [f"'{factor}'" for factor in sorted(factors)]
    if len(quoted) == 1:
        noun, names = "factor", quoted[0]
    else:
        noun, names = "factors", ", ".join(quoted[:-1]) + " and " + quoted[-1]
    return f"The design cannot be run on the guided path without the stated {noun} {names}."


# --- package directories ----------------------------------------------------------

BOUND = "package:rules:score"
DECLARATIONS = _declarations_text(_declaration("score-rule", "rules", "score"))


def _computational(pid: str, reference: Any = BOUND, **extra: Any) -> dict[str, Any]:
    parameters: dict[str, Any] = dict(extra.pop("parameters", {}))
    if reference is not _OMITTED:
        parameters["entry_point"] = reference
    return {
        "id": pid,
        "executor": {"mode": "computational", "parameters": parameters},
        "context_policy": "public",
        **extra,
    }


def _stochastic(pid: str, reference: Any = BOUND, **extra: Any) -> dict[str, Any]:
    parameters: dict[str, Any] = dict(extra.pop("parameters", {}))
    if reference is not _OMITTED:
        parameters["function"] = reference
    return {
        "id": pid,
        "executor": {"mode": "stochastic", "parameters": parameters},
        "context_policy": "public",
        **extra,
    }


def _marked(pid: str, **extra: Any) -> dict[str, Any]:
    executor: dict[str, Any] = {"mode": "deterministic", "supplied_at_run_time": True}
    if "parameters" in extra:
        executor["parameters"] = extra.pop("parameters")
    return {"id": pid, "executor": executor, "context_policy": "public", **extra}


def _unmarked(pid: str, **extra: Any) -> dict[str, Any]:
    return {"id": pid, "executor": {"mode": "deterministic"}, "context_policy": "public", **extra}


OUTPUTS = [{"artifact_type": "note", "schema_ref": "note-schema"}]
EFFECTS = [{"field": "counter", "op": "set"}]

MAKERS = {"computational": _computational, "stochastic": _stochastic}
REASONS = {"computational": COMPUTATIONAL_REASON, "stochastic": STOCHASTIC_REASON}


def _write_package(
    root: Path,
    processes: list[dict[str, Any]],
    declarations: Any = DECLARATIONS,
    *,
    factors: list[str] = (),  # type: ignore[assignment]
) -> Path:
    """A package directory with ``openness.yaml``, ``protocol.yaml`` and ``code/``.

    ``declarations`` is written as ``code/declarations.yaml``: ``str`` as text,
    ``bytes`` as given, ``None`` not at all. No ``code/*.py`` is written.
    """
    package = root / "package"
    package.mkdir(parents=True, exist_ok=True)
    base = {"schema_version": "1.0", "study_id": "declared-study"}
    (package / "openness.yaml").write_text(
        yaml.safe_dump({**base, "processes": copy.deepcopy(processes)}, sort_keys=False)
    )
    protocol = {
        **base,
        "time_model": {"type": "rounds", "start": 0, "end": 2},
        "factors": [{"id": factor, "levels": ["low", "high"]} for factor in factors],
    }
    (package / "protocol.yaml").write_text(yaml.safe_dump(protocol, sort_keys=False))
    if declarations is not None:
        (package / "code").mkdir(exist_ok=True)
        data = declarations if isinstance(declarations, bytes) else str(declarations).encode()
        (package / "code" / "declarations.yaml").write_bytes(data)
    return package


def _issues(package: Path, agent_session: Any = _OMITTED) -> list[dict[str, Any]]:
    from genesis.elicitation import (
        WorkflowRegistry,
        guided_needs_study_code_issues,
        known_checklist_ids,
    )

    workflow = WorkflowRegistry(WORKFLOWS, checklist_ids=known_checklist_ids()).get(
        "three-layer-study"
    )
    stage = workflow.stage("openness")
    if agent_session is _OMITTED:
        return guided_needs_study_code_issues(package, workflow=workflow, stage=stage)
    return guided_needs_study_code_issues(
        package, workflow=workflow, stage=stage, agent_session=agent_session
    )


def _issue(pid: str, message: str) -> dict[str, Any]:
    return {
        "code": GUIDED,
        "severity": "error",
        "source_file": "openness.yaml",
        "json_pointer": f"/openness/processes/{pid}/executor",
        "path": f"openness.processes.{pid}.executor",
        "message": message,
    }


def _bindings(declarations: Any) -> set[tuple[str, str]]:
    """The compiler's bindings over the same ``code/declarations.yaml`` bytes."""
    from genesis import compiler

    # The Issue lets the Developer rename the helper to export it.
    exported = "declared_package_bindings"
    rule = getattr(compiler, "_declared_package_bindings", None) or getattr(compiler, exported)
    if declarations is None:
        return rule({})
    data = declarations if isinstance(declarations, bytes) else str(declarations).encode()
    return rule({"code/declarations.yaml": data})


# --- 1. A bound process passes in an agent session ---------------------------------


@pytest.mark.parametrize("mode", ["computational", "stochastic"])
def test_bound_process_passes_in_an_agent_session(tmp_path: Path, mode: str) -> None:
    package = _write_package(tmp_path, [MAKERS[mode]("proc-score")])
    assert _issues(package, agent_session=True) == []


@pytest.mark.parametrize("mode", ["computational", "stochastic"])
def test_bound_process_is_refused_with_the_keyword_false(tmp_path: Path, mode: str) -> None:
    package = _write_package(tmp_path, [MAKERS[mode]("proc-score")])
    assert _issues(package, agent_session=False) == [
        _issue("proc-score", _today("proc-score", REASONS[mode]))
    ]


@pytest.mark.parametrize("mode", ["computational", "stochastic"])
def test_bound_process_is_refused_without_the_keyword(tmp_path: Path, mode: str) -> None:
    """A pin: today's call is unchanged for a bound process."""
    package = _write_package(tmp_path, [MAKERS[mode]("proc-score")])
    assert _issues(package) == [_issue("proc-score", _today("proc-score", REASONS[mode]))]


# --- 2. Everything else stays refused in an agent session --------------------------

UNBOUND_REFERENCES = {
    "other-function": "package:rules:other",
    "other-module": "package:helpers:score",
    "function-case": "package:rules:Score",
    "module-case": "package:Rules:score",
    "function-extra-character": "package:rules:scores",
    "module-missing-character": "package:rule:score",
    "trailing-space": "package:rules:score ",
}

DECLARATION_FILES: dict[str, Any] = {
    "absent": None,
    "not-yaml": b"functions: [unclosed\n  - : :\n",
    "not-utf8": b"\xff\xfe\x00functions",
    "list": "- module: rules\n  function: score\n",
    "scalar": "just some text\n",
    "empty": "",
    "no-functions": yaml.safe_dump({"schema_version": "1.0", "study_id": "declared-study"}),
    "functions-mapping": yaml.safe_dump(
        {"functions": {"score-rule": {"module": "rules", "function": "score"}}}
    ),
    "functions-string": yaml.safe_dump({"functions": "rules:score"}),
}

# (process, reason) for (c) to (f); declarations bind package:rules:score.
OTHER_REFUSALS: dict[str, tuple[dict[str, Any], str]] = {
    "outside-computational": (_computational("proc-x", "rules:score"), COMPUTATIONAL_REASON),
    "outside-stochastic": (_stochastic("proc-x", "study_code:draw"), STOCHASTIC_REASON),
    "missing-computational": (_computational("proc-x", _OMITTED), COMPUTATIONAL_REASON),
    "missing-stochastic": (_stochastic("proc-x", _OMITTED), STOCHASTIC_REASON),
    "empty-computational": (_computational("proc-x", ""), COMPUTATIONAL_REASON),
    "empty-stochastic": (_stochastic("proc-x", ""), STOCHASTIC_REASON),
    "marked": (_marked("proc-x"), MARKED_REASON),
    "unmarked-outputs": (_unmarked("proc-x", outputs=OUTPUTS), OUTPUTS_REASON),
    "unmarked-state-effects": (_unmarked("proc-x", state_effects=EFFECTS), EFFECTS_REASON),
    "unmarked-both": (_unmarked("proc-x", outputs=OUTPUTS, state_effects=EFFECTS), BOTH_REASON),
}


@pytest.mark.parametrize("mode", ["computational", "stochastic"])
@pytest.mark.parametrize("case", sorted(UNBOUND_REFERENCES))
def test_unbound_package_reference_is_refused_in_an_agent_session(
    tmp_path: Path, case: str, mode: str
) -> None:
    """2(a): no entry binds the reference, by case or by a character."""
    package = _write_package(tmp_path, [MAKERS[mode]("proc-x", UNBOUND_REFERENCES[case])])
    assert _issues(package, agent_session=True) == [
        _issue("proc-x", _agent("proc-x", REASONS[mode]))
    ]


@pytest.mark.parametrize("mode", ["computational", "stochastic"])
@pytest.mark.parametrize("case", sorted(DECLARATION_FILES))
def test_package_reference_without_a_usable_declarations_file_is_refused(
    tmp_path: Path, case: str, mode: str
) -> None:
    """2(b): the file is absent, does not parse, is not a mapping or has no list."""
    package = _write_package(tmp_path, [MAKERS[mode]("proc-x")], DECLARATION_FILES[case])
    assert _issues(package, agent_session=True) == [
        _issue("proc-x", _agent("proc-x", REASONS[mode]))
    ]


@pytest.mark.parametrize("case", sorted(OTHER_REFUSALS))
def test_other_study_code_executor_is_refused_in_an_agent_session(
    tmp_path: Path, case: str
) -> None:
    """2(c) to (f): outside, missing or empty references and both deterministic shapes."""
    process, reason = OTHER_REFUSALS[case]
    package = _write_package(tmp_path, [process])
    assert _issues(package, agent_session=True) == [_issue("proc-x", _agent("proc-x", reason))]


MIXED: dict[str, tuple[dict[str, Any], Any, str]] = {
    "unbound": (
        _computational("proc-x", "package:rules:Score"),
        DECLARATIONS,
        COMPUTATIONAL_REASON,
    ),
    **{
        f"refused-{case}": (process, DECLARATIONS, reason)
        for case, (process, reason) in OTHER_REFUSALS.items()
    },
}


@pytest.mark.parametrize("bound_mode", ["computational", "stochastic"])
@pytest.mark.parametrize("case", sorted(MIXED))
def test_mixed_package_gets_one_issue_for_the_refused_process(
    tmp_path: Path, case: str, bound_mode: str
) -> None:
    process, declarations, reason = MIXED[case]
    package = _write_package(tmp_path, [MAKERS[bound_mode]("proc-score"), process], declarations)
    assert _issues(package, agent_session=True) == [_issue("proc-x", _agent("proc-x", reason))]


# --- 3. The binding rule is the compiler's -----------------------------------------

PARITY_DECLARATIONS: dict[str, Any] = {
    "binds-score": DECLARATIONS,
    "binds-two": _declarations_text(
        _declaration("score-rule", "rules", "score"),
        _declaration("tally-rule", "helpers", "tally"),
    ),
    # Entries compile refuses for another reason still bind their pair.
    "binds-without-assumption": yaml.safe_dump(
        {"functions": [{"id": "x", "module": "rules", "function": "score"}]}
    ),
    "binds-beside-a-bad-entry": yaml.safe_dump(
        {
            "functions": [
                "not-a-mapping",
                {"module": 1, "function": "score"},
                {"module": "rules", "function": None},
                {"module": "rules", "function": "score"},
            ]
        }
    ),
    "only-bad-entries": yaml.safe_dump(
        {"functions": [{"module": ["rules"], "function": "score"}, {"module": "rules"}]}
    ),
    "binds-other-case": _declarations_text(_declaration("score-rule", "Rules", "Score")),
    **DECLARATION_FILES,
}
PARITY_REFERENCES = (
    "package:rules:score",
    "package:helpers:tally",
    "package:rules:Score",
    "package:Rules:Score",
    "package:rules:other",
)


@pytest.mark.parametrize("mode", ["computational", "stochastic"])
@pytest.mark.parametrize("declarations", sorted(PARITY_DECLARATIONS))
def test_exemption_agrees_with_the_compilers_bindings(
    tmp_path: Path, declarations: str, mode: str
) -> None:
    data = PARITY_DECLARATIONS[declarations]
    processes = [
        MAKERS[mode](f"proc-{index}", reference)
        for index, reference in enumerate(PARITY_REFERENCES)
    ]
    package = _write_package(tmp_path, processes, data)
    bindings = _bindings(data)
    refused = {
        str(issue["json_pointer"]).split("/")[3] for issue in _issues(package, agent_session=True)
    }
    for index, reference in enumerate(PARITY_REFERENCES):
        _package, module, function = reference.split(":")
        bound = (module, function) in bindings
        assert (f"proc-{index}" not in refused) == bound, (reference, bindings, refused)


def test_binding_without_its_module_is_exempted(tmp_path: Path) -> None:
    """Compile refuses this entry with ``DECLARATION_NO_CODE``; the exemption does not."""
    package = _write_package(tmp_path, [_computational("proc-score")])
    assert not (package / "code" / "rules.py").exists()
    assert ("rules", "score") in _bindings(DECLARATIONS)
    assert _issues(package, agent_session=True) == []


# --- 4. The agent-session message ---------------------------------------------------

MESSAGE_CASES: dict[str, tuple[dict[str, Any], str]] = {
    "unbound-computational": (
        _computational("proc-x", "package:rules:other"),
        COMPUTATIONAL_REASON,
    ),
    "unbound-stochastic": (_stochastic("proc-x", "package:rules:other"), STOCHASTIC_REASON),
    "outside-computational": (_computational("proc-x", "rules:score"), COMPUTATIONAL_REASON),
    "missing-stochastic": (_stochastic("proc-x", _OMITTED), STOCHASTIC_REASON),
    "marked": (_marked("proc-x"), MARKED_REASON),
    "unmarked-outputs": (_unmarked("proc-x", outputs=OUTPUTS), OUTPUTS_REASON),
    "unmarked-state-effects": (_unmarked("proc-x", state_effects=EFFECTS), EFFECTS_REASON),
    "unmarked-both": (_unmarked("proc-x", outputs=OUTPUTS, state_effects=EFFECTS), BOTH_REASON),
}


@pytest.mark.parametrize("case", sorted(MESSAGE_CASES))
def test_agent_session_message_is_pinned(tmp_path: Path, case: str) -> None:
    process, reason = MESSAGE_CASES[case]
    package = _write_package(tmp_path, [process])
    (issue,) = _issues(package, agent_session=True)
    assert issue["message"] == _agent("proc-x", reason)
    assert "cannot be built by the guided path" not in issue["message"]
    assert "agent path" not in issue["message"]


@pytest.mark.parametrize("keyword", ["omitted", "false"])
@pytest.mark.parametrize("case", sorted(MESSAGE_CASES))
def test_guided_message_is_unchanged(tmp_path: Path, case: str, keyword: str) -> None:
    process, reason = MESSAGE_CASES[case]
    package = _write_package(tmp_path, [process])
    flag = _OMITTED if keyword == "omitted" else False
    assert _issues(package, agent_session=flag) == [_issue("proc-x", _today("proc-x", reason))]


def _reads(factor: str) -> dict[str, Any]:
    """Executor parameters through which a process reads ``factor``."""
    return {"parameters": {"reads": f"condition.factors.{factor}"}}


def _factor_package(root: Path) -> Path:
    """``tone`` is read by a bound process and a marked one; ``audience`` by a marked one."""
    processes = [
        _computational("proc-score", **_reads("tone")),
        _marked("proc-tone", **_reads("tone")),
        _marked("proc-audience", **_reads("audience")),
    ]
    return _write_package(root, processes, factors=["tone", "audience"])


def _by_process(issues: list[dict[str, Any]]) -> dict[str, str]:
    return {str(issue["json_pointer"]).split("/")[3]: str(issue["message"]) for issue in issues}


def test_agent_session_appends_the_factor_sentence_only_for_refused_readers(
    tmp_path: Path,
) -> None:
    """An exempted process is not a refused reader, so ``tone`` is not named."""
    messages = _by_process(_issues(_factor_package(tmp_path), agent_session=True))
    assert set(messages) == {"proc-tone", "proc-audience"}
    assert messages["proc-tone"] == _agent("proc-tone", MARKED_REASON)
    agent_text = _agent("proc-audience", MARKED_REASON)
    assert messages["proc-audience"].startswith(agent_text + " ")
    tail = messages["proc-audience"][len(agent_text) + 1 :]
    assert "'audience'" in tail
    assert "'tone'" not in tail
    assert tail == _factor_sentence("audience")


def test_guided_factor_sentence_is_unchanged(tmp_path: Path) -> None:
    """A pin: without the keyword the bound process is refused and ``tone`` is named."""
    messages = _by_process(_issues(_factor_package(tmp_path)))
    assert messages == {
        "proc-score": f"{_today('proc-score', COMPUTATIONAL_REASON)} {_factor_sentence('tone')}",
        "proc-tone": f"{_today('proc-tone', MARKED_REASON)} {_factor_sentence('tone')}",
        "proc-audience": (
            f"{_today('proc-audience', MARKED_REASON)} {_factor_sentence('audience')}"
        ),
    }


# --- 5. The preview and the re-approval read the session's mode ----------------------


def _bound_process() -> dict[str, Any]:
    return {
        "id": "proc-score",
        "executor": {"mode": "computational", "parameters": {"entry_point": BOUND}},
        "context_policy": "public",
        "trigger": {"type": "phase", "phase": 0, "repeat": True},
    }


BIND = {"op": "replace", "path": "/openness/processes", "value": [_bound_process()]}
ADD_RULES = _code("add", "rules.py", RULES)
ADD_DECLARATIONS = _code("add", "declarations.yaml", DECLARATIONS)
OPENNESS_WITH_CODE = [BIND, ADD_RULES, ADD_DECLARATIONS]
UNRELATED_DECLARATIONS = _declarations_text(_declaration("other-rule", "rules", "other"))


def _code_dir(service: GenesisService, specification_id: str = SPEC_ID) -> Path:  # noqa: F811
    return service._specification_dir(specification_id) / "code"


def _write_live(service: GenesisService, files: dict[str, str]) -> None:  # noqa: F811
    code_dir = _code_dir(service)
    code_dir.mkdir(parents=True, exist_ok=True)
    for name, text in files.items():
        (code_dir / name).write_bytes(text.encode("utf-8"))


def _agent_at_openness(
    service: GenesisService,  # noqa: F811
    live: dict[str, str] | None = None,
) -> str:
    session_id = _start_agent(service)
    _drive_to(service, session_id, "openness")
    if live:
        _write_live(service, live)
    service.record_elicitation_statement(
        session_id, "The score rule sets the counter each phase.", recorded_by=AGENT
    )
    return session_id


def _propose(
    service: GenesisService,  # noqa: F811
    session_id: str,
    operations: list[dict[str, Any]],
) -> dict[str, Any]:
    proposal = _proposal(service, session_id, operations=operations)
    return service.propose_elicitation_edit(session_id, proposal, proposed_by=AGENT)


def _guided_errors(preview: dict[str, Any]) -> list[dict[str, Any]]:
    return [error for error in preview["validation"]["errors"] if error["code"] == GUIDED]


def test_agent_preview_of_a_bound_process_with_its_code_is_approved(
    service: GenesisService,  # noqa: F811
) -> None:
    """5(a)."""
    session_id = _agent_at_openness(service)
    view = _propose(service, session_id, OPENNESS_WITH_CODE)
    assert _guided_errors(view["pending_preview"]) == []
    approved = service.approve_elicitation_stage(session_id, approved_by=RESEARCHER)
    assert approved["stages"]["openness"]["status"] == "approved"
    assert approved["current_stage"] == "theory"
    processes = yaml.safe_load((service._specification_dir(SPEC_ID) / "openness.yaml").read_text())
    assert [process["id"] for process in processes["processes"]] == ["proc-score"]


def _assert_refused_for_proc_score(
    service: GenesisService,  # noqa: F811
    session_id: str,
    view: dict[str, Any],
) -> None:
    errors = _guided_errors(view["pending_preview"])
    assert [error["message"] for error in errors] == [_agent("proc-score", COMPUTATIONAL_REASON)]
    assert errors[0]["path"] == "/openness/processes/proc-score/executor"
    spec_before = _spec_state(service)
    with pytest.raises(ValueError, match=rf"^{INVALID}") as refused:
        service.approve_elicitation_stage(session_id, approved_by=RESEARCHER)
    assert "proc-score" in str(refused.value)
    assert _spec_state(service) == spec_before
    assert _stored(service, session_id).stages["openness"].status != "approved"


def test_agent_preview_without_a_declaration_is_refused(
    service: GenesisService,  # noqa: F811
) -> None:
    """5(b): no live or proposed ``declarations.yaml`` binds the reference."""
    session_id = _agent_at_openness(service)
    view = _propose(service, session_id, [BIND, ADD_RULES])
    _assert_refused_for_proc_score(service, session_id, view)


@pytest.mark.parametrize("removal", ["remove-file", "replace-without-entry"])
def test_agent_preview_whose_code_operations_remove_the_live_binding_is_refused(
    service: GenesisService,  # noqa: F811
    removal: str,
) -> None:
    """5(b): the candidate's bindings decide, not the live ones."""
    session_id = _agent_at_openness(service, {"rules.py": RULES, "declarations.yaml": DECLARATIONS})
    operation = (
        _code("remove", "declarations.yaml")
        if removal == "remove-file"
        else _code("replace", "declarations.yaml", UNRELATED_DECLARATIONS)
    )
    view = _propose(service, session_id, [BIND, operation])
    _assert_refused_for_proc_score(service, session_id, view)


def test_agent_preview_bound_by_the_live_declaration_is_approved(
    service: GenesisService,  # noqa: F811
) -> None:
    """5(a)/(b): with no code operation, the candidate's bindings are the live ones."""
    session_id = _agent_at_openness(service, {"rules.py": RULES, "declarations.yaml": DECLARATIONS})
    view = _propose(service, session_id, [BIND])
    assert _guided_errors(view["pending_preview"]) == []
    approved = service.approve_elicitation_stage(session_id, approved_by=RESEARCHER)
    assert approved["stages"]["openness"]["status"] == "approved"


def test_guided_preview_of_a_bound_process_is_refused_as_today(
    service: GenesisService,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """5(c), a pin: the live declaration binds the reference, and guided still refuses."""
    session_id = _start_guided(service)
    service.submit_elicitation_message(session_id, "A complete bounded governance study.")
    service.draft_elicitation(session_id)
    service.preview_elicitation_stage(session_id)
    service.approve_elicitation_stage(session_id, approved_by=RESEARCHER)
    assert service.get_elicitation(session_id)["current_stage"] == "openness"
    _write_live(service, {"rules.py": RULES, "declarations.yaml": DECLARATIONS})
    monkeypatch.setitem(STAGE_PATCHES, "openness", [BIND])
    service.submit_elicitation_message(session_id, "The score rule sets the counter.")
    service.draft_elicitation(session_id)
    view = service.preview_elicitation_stage(session_id)
    preview = view.get("pending_preview") or view
    errors = _guided_errors(preview)
    assert [error["message"] for error in errors] == [_today("proc-score", COMPUTATIONAL_REASON)]
    spec_before = _spec_state(service)
    with pytest.raises(ValueError, match=rf"^{INVALID}") as refused:
        service.approve_elicitation_stage(session_id, approved_by=RESEARCHER)
    assert _today("proc-score", COMPUTATIONAL_REASON) in str(refused.value)
    assert _spec_state(service) == spec_before


def _openness_needing_review_with_a_bound_process(service: GenesisService) -> str:  # noqa: F811
    """An agent session whose openness, approved with a bound process, is ``needs_review``."""
    session_id = _agent_at_openness(service)
    _propose(service, session_id, OPENNESS_WITH_CODE)
    service.approve_elicitation_stage(session_id, approved_by=RESEARCHER)
    assert _stored(service, session_id).current_stage == "theory"
    service.reopen_elicitation_stage(session_id, "study-foundation")
    service.preview_elicitation_stage(session_id)
    service.approve_elicitation_stage(session_id, approved_by=RESEARCHER)
    view = service.get_elicitation(session_id)
    assert view["current_stage"] == "openness"
    assert view["stages"]["openness"]["status"] == "needs_review"
    assert _stored(service, session_id).pending_patch is None
    return session_id


def test_agent_unchanged_reapproval_of_a_bound_process_succeeds(
    service: GenesisService,  # noqa: F811
) -> None:
    """5(d)."""
    session_id = _openness_needing_review_with_a_bound_process(service)
    approved = service.approve_elicitation_stage(session_id, approved_by=RESEARCHER)
    assert approved["stages"]["openness"]["status"] == "approved"
    assert approved["current_stage"] == "theory"


def test_agent_unchanged_reapproval_without_the_live_binding_is_refused(
    service: GenesisService,  # noqa: F811
) -> None:
    """5(e): the live declarations decide, and the refusal writes nothing."""
    session_id = _openness_needing_review_with_a_bound_process(service)
    _write_live(service, {"declarations.yaml": UNRELATED_DECLARATIONS})
    store_before = _store_bytes(service)
    spec_before = _spec_state(service)
    with pytest.raises(ValueError, match=rf"^{INVALID}") as refused:
        service.approve_elicitation_stage(session_id, approved_by=RESEARCHER)
    assert "proc-score" in str(refused.value)
    assert _agent("proc-score", COMPUTATIONAL_REASON) in str(refused.value)
    assert _store_bytes(service) == store_before
    assert _spec_state(service) == spec_before


def test_guided_unchanged_reapproval_of_a_bound_process_is_refused_as_today(
    service: GenesisService,  # noqa: F811
) -> None:
    """5(f), a pin: a guided session's re-approval refuses a live bound process."""
    session_id = _start_guided(service)
    for _stage in ("study-foundation", "openness"):
        service.submit_elicitation_message(session_id, "A complete bounded governance study.")
        service.draft_elicitation(session_id)
        service.preview_elicitation_stage(session_id)
        service.approve_elicitation_stage(session_id, approved_by=RESEARCHER)
    assert service.get_elicitation(session_id)["current_stage"] == "theory"
    service.reopen_elicitation_stage(session_id, "study-foundation")
    service.preview_elicitation_stage(session_id)
    service.approve_elicitation_stage(session_id, approved_by=RESEARCHER)
    view = service.get_elicitation(session_id)
    assert view["current_stage"] == "openness"
    assert view["stages"]["openness"]["status"] == "needs_review"

    openness = service._specification_dir(SPEC_ID) / "openness.yaml"
    document = yaml.safe_load(openness.read_text())
    document["processes"] = [_bound_process()]
    openness.write_text(yaml.safe_dump(document, sort_keys=False))
    _write_live(service, {"rules.py": RULES, "declarations.yaml": DECLARATIONS})

    store_before = _store_bytes(service)
    spec_before = _spec_state(service)
    with pytest.raises(ValueError, match=rf"^{INVALID}") as refused:
        service.approve_elicitation_stage(session_id, approved_by=RESEARCHER)
    assert _today("proc-score", COMPUTATIONAL_REASON) in str(refused.value)
    assert _store_bytes(service) == store_before
    assert _spec_state(service) == spec_before


# --- 6 to 8. End to end, offline --------------------------------------------------

NEW_ID = "declared-code-study"
# The declaration compile accepts for an elicited specification: stated
# assumption, rationale and evidence, and ``draws_random`` false for a
# computational process.
NEW_DECLARATIONS = yaml.safe_dump(
    {
        "schema_version": "1.0",
        "study_id": NEW_ID,
        "functions": [_declaration("score-rule", "rules", "score")],
    },
    sort_keys=False,
)
NEW_OPENNESS = [BIND, ADD_RULES, _code("add", "declarations.yaml", NEW_DECLARATIONS)]


def _completed_with_code(service: GenesisService) -> tuple[str, list[dict[str, Any]]]:  # noqa: F811
    """One agent session through all five stages, the openness stage carrying code.

    The session creates its specification, so its record says ``elicitation``.
    Every provider call raises from the start: the whole session is scripted.
    """
    AgentScriptedProvider.forbid = True
    AgentScriptedProvider.calls.clear()
    session_id = _start_agent(service, NEW_ID)
    approved_operations: list[dict[str, Any]] = []
    for stage in STAGE_ORDER:
        assert service.get_elicitation(session_id)["current_stage"] == stage
        service.record_elicitation_statement(
            session_id, f"The researcher's account of {stage}.", recorded_by=AGENT
        )
        operations = NEW_OPENNESS if stage == "openness" else list(STAGE_PATCHES[stage])
        view = _propose(service, session_id, copy.deepcopy(operations))
        assert _guided_errors(view["pending_preview"]) == [], stage
        if stage == "openness":
            approved_operations = list(_stored(service, session_id).pending_patch["operations"])
        service.approve_elicitation_stage(session_id, approved_by=RESEARCHER)
    return session_id, approved_operations


def _live_code(service: GenesisService) -> dict[str, bytes]:  # noqa: F811
    code_dir = _code_dir(service, NEW_ID)
    return {
        path.relative_to(code_dir).as_posix(): path.read_bytes()
        for path in sorted(code_dir.rglob("*"))
        if path.is_file()
    }


def test_agent_session_completes_with_package_code(
    service: GenesisService,  # noqa: F811
) -> None:
    """Criterion 6."""
    session_id, _operations = _completed_with_code(service)
    view = service.get_elicitation(session_id)
    assert view["status"] == "completed"
    assert {stage: view["stages"][stage]["status"] for stage in STAGE_ORDER} == dict.fromkeys(
        STAGE_ORDER, "approved"
    )
    specification = service.get_specification(NEW_ID)
    assert specification["status"] == "approved"
    openness_entries = [
        entry for entry in specification["elicitation_approvals"] if entry["stage"] == "openness"
    ]
    assert openness_entries
    assert all(entry.get("proposed_by") == AGENT for entry in openness_entries)
    assert AgentScriptedProvider.calls == []


def test_completed_agent_session_compiles_with_the_code_in_the_closure(
    service: GenesisService,  # noqa: F811
) -> None:
    """Criterion 7."""
    from genesis.service import _process_code_labels

    _session_id, operations = _completed_with_code(service)
    build = service.compile_study(None, "builds/declared", specification_id=NEW_ID)
    assert not build.get("issues"), build.get("issues")
    build_path = Path(build["path"])
    if not build_path.is_absolute():
        build_path = service.resolve_path(build_path)

    values = {
        str(operation["path"])[len("/code/") :]: str(operation["value"]).encode("utf-8")
        for operation in operations
        if str(operation["path"]).startswith("/code/")
    }
    assert values == {"rules.py": RULES.encode(), "declarations.yaml": NEW_DECLARATIONS.encode()}
    live = _live_code(service)
    for name in ("rules.py", "declarations.yaml"):
        closure_bytes = (build_path / "closure" / "code" / name).read_bytes()
        assert closure_bytes == values[name], name
        assert closure_bytes == live[name], name

    processes = json.loads((build_path / "processes.json").read_text())
    labels = _process_code_labels(processes, build_path)
    assert labels["proc-score"]["opaque"] is False
    assert labels["proc-score"]["outside_code"] is False
    assert AgentScriptedProvider.calls == []


def test_completed_agent_session_has_one_record_and_a_matching_snapshot(
    service: GenesisService,  # noqa: F811
) -> None:
    """Criterion 8."""
    session_id, _operations = _completed_with_code(service)
    record = service.get_specification(NEW_ID)["provenance"]
    assert record["origin"] == "elicitation"
    assert record["sessions"] == [session_id]

    versions = service.persistence.list_package_versions(NEW_ID)
    snapshot = service.get_package_snapshot(NEW_ID, int(versions[-1]["version"]))
    snapshot_code = {
        name[len("code/") :]: text
        for name, text in snapshot["files"].items()
        if name.startswith("code/")
    }
    live = _live_code(service)
    assert set(live) == {"rules.py", "declarations.yaml"}
    assert snapshot_code == {name: data.decode("utf-8") for name, data in live.items()}


# --- 9. Documentation --------------------------------------------------------------


def _section_5_1() -> str:
    text = read_private(ARCHITECTURE)
    start = text.index("### 5.1 ")
    end = text.index("### 5.2 ", start)
    return text[start:end]


def _normalized_text(text: str) -> str:
    return re.sub(r"\s+", " ", text)


def test_architecture_section_describes_agent_proposed_code() -> None:
    """Criterion 9: §5.1 says each of the five things, in its own words.

    Each check names terms the paragraph cannot describe its point without; the
    wording around them is the Developer's.
    """
    section = _normalized_text(_section_5_1())
    lowered = section.lower()
    # Code operations at the openness stage, covered by evidence, editable by the researcher.
    assert "/code/<module>.py" in section
    assert "/code/declarations.yaml" in section
    assert "evidence" in lowered
    assert "edit_elicitation_draft" in section or "researcher may edit" in lowered
    # The preview's overlay, its per-file diff, its declarations view and the digest.
    assert "overlay" in lowered
    assert "diff" in lowered
    assert "code_digest" in section or "digest" in lowered
    # Only the researcher's approval writes the code; a stale code/ is refused.
    assert "PATCH_BASE_STALE" in section
    assert "transaction" in lowered
    # The agent-session exemption, by the declarations file's bindings.
    assert "package:" in section
    assert "computational" in section
    assert "stochastic" in section
    assert re.search(r"binds|bound", section)
    # A guided session still refuses code operations and every study-code executor.
    assert re.search(r"guided session[^.]*(refuse|cannot)", lowered)
