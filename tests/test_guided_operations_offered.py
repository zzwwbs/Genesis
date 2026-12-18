"""The guided openness stage offers ``mode: operations`` (Issue #417).

Slice ``guided-operations-offer-matches-approval``, the second part of the
planned slice ``guided-path-offers-operations`` (design note T9). The first part
(#415) made openness approval accept an operations process whose only errors are
caused by a missing domain declaration. This part makes the offer match: the
2.0 openness stage text, and so both openness drafting requests, offer
``route``, ``aggregate`` and ``rank`` with their parameters, the compile checks
they meet and the predicate limit, and keep "needs code" for what those
operations cannot express.

Entry points, as the Issue names them: the ``instructions`` of
``workflows/three-layer-study/stages/10-openness.yaml`` read whole (as ``_flat``
of ``tests/test_openness_declarative_executors_offered.py`` reads them), the two
requests ``_requests`` of ``tests/test_drafting_prompts_state_the_grammar.py``
builds, ``genesis.runtime.CORE_OPERATIONS`` and ``_AGGREGATE_OPS``,
``genesis.compiler._OPERATION_KEYS`` and ``_validate_operations_processes``,
``genesis.elicitation._guided_executor_refusal`` and
``guided_needs_study_code_issues``, the guided service calls driven by the
scripted helpers of ``tests/test_guided_scope_stated.py``, and ``README.md``.
No provider call is made.
"""

from __future__ import annotations

import copy
import importlib.util
import re
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
import yaml

from genesis.service import GenesisService

REPO = Path(__file__).resolve().parents[1]
WORKFLOWS = REPO / "workflows"
OPENNESS_STAGE = WORKFLOWS / "three-layer-study" / "stages" / "10-openness.yaml"
README = REPO / "README.md"


def _load_test_module(name: str) -> ModuleType:
    path = Path(__file__).with_name(f"{name}.py")
    spec = importlib.util.spec_from_file_location(f"_guided_operations_{name}", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


GRAMMAR = _load_test_module("test_drafting_prompts_state_the_grammar")
SCOPE = _load_test_module("test_guided_scope_stated")
OFFERED = _load_test_module("test_openness_declarative_executors_offered")
_requests = GRAMMAR._requests
service = GRAMMAR.service  # the fixture: a GenesisService with a scripted profile

_flat = OFFERED._flat
_list_segment = OFFERED._list_segment
_listed = OFFERED._listed
NEEDS_CODE_PHRASES = OFFERED.NEEDS_CODE_PHRASES

CORE_MARKER = "core operations:"
AGGREGATE_MARKER = "aggregate ops:"
WRITE_FORM = "{state, op, key}"
DECLARATION_FORM = "{field, op, key}"
DEFERRED = "(deferred until the domain stage)"


def _instructions() -> str:
    stage = yaml.safe_load(OPENNESS_STAGE.read_text())
    return _flat(str(stage["instructions"]))


def _plain(text: str) -> str:
    """The text without code backticks, so `route` and route read alike."""
    return text.replace("`", "")


def _sentences(text: str) -> list[str]:
    """Split as ``test_the_2_0_openness_text_states_the_reads_condition_line_once`` splits."""
    return re.split(r"(?<=\.)\s", text)


def _word(word: str, text: str) -> bool:
    return re.search(rf"(?<![\w-]){re.escape(word)}(?![\w-])", text) is not None


def _sentence_holding(text: str, word: str) -> str:
    found = [sentence for sentence in _sentences(text) if _word(word, _plain(sentence))]
    assert found, f"no sentence of the openness text holds {word!r}"
    return found[0]


def _sentences_holding_all(text: str, anchor: str, words: tuple[str, ...]) -> list[str]:
    return [
        sentence
        for sentence in _sentences(text)
        if _word(anchor, _plain(sentence)) and all(_word(w, _plain(sentence)) for w in words)
    ]


# --- criterion 1: the stage text offers mode: operations ---------------------------


def test_stage_text_offers_mode_operations_for_a_fixed_rule() -> None:
    text = _plain(_instructions())
    assert "mode: operations" in text, text
    assert "operations executor needs parameters.operations" in text.lower(), text
    assert _word("ordered", text.lower()), text
    for word in ("op", "id", "writes"):
        assert _word(word, text), word
    # A later operation reads an earlier one's result.
    assert "result:<id>" in text, text


# --- criterion 2: the operation list and the aggregate ops agree with the code -----


def test_stage_text_lists_exactly_the_core_operations() -> None:
    from genesis.runtime import CORE_OPERATIONS

    assert _listed(_instructions(), CORE_MARKER) == set(CORE_OPERATIONS)


def test_stage_text_lists_exactly_the_aggregate_ops() -> None:
    from genesis.runtime import _AGGREGATE_OPS

    assert _listed(_instructions(), AGGREGATE_MARKER) == set(_AGGREGATE_OPS)


# --- criterion 3: each operation's parameters ---------------------------------------


def test_stage_text_names_every_key_the_compiler_allows_for_each_operation() -> None:
    from genesis.compiler import _OPERATION_KEYS
    from genesis.runtime import CORE_OPERATIONS

    text = _plain(_instructions())
    for op in CORE_OPERATIONS:
        for key in sorted(_OPERATION_KEYS[op]):
            assert _word(key, text), (op, key)


NESTED_WORDS = (
    "name",
    "field",
    "direction",
    "key",
    "count",
    "asc",
    "desc",
    "keyed_by",
    "id_field",
    "list_field",
    "item",
    "actor",
)


@pytest.mark.parametrize("word", NESTED_WORDS)
def test_stage_text_names_the_nested_forms(word: str) -> None:
    assert _word(word, _plain(_instructions())), word


def test_stage_text_says_k_is_a_positive_integer() -> None:
    assert "positive integer" in _instructions().lower()


def test_the_aggregates_sentence_names_name_op_and_field() -> None:
    found = _sentences_holding_all(_instructions(), "aggregates", ("name", "op", "field"))
    assert found, _instructions()


def test_the_order_by_sentence_names_field_and_direction() -> None:
    found = _sentences_holding_all(_instructions(), "order_by", ("field", "direction"))
    assert found, _instructions()


def test_the_keyed_by_sentence_names_item_and_actor() -> None:
    found = _sentences_holding_all(_instructions(), "keyed_by", ("item", "actor"))
    assert found, _instructions()


# --- criterion 4: the compile checks and the predicate limit ------------------------


def test_stage_text_names_the_write_and_the_declaration_forms_apart() -> None:
    text = _plain(_instructions())
    assert WRITE_FORM in text, text
    assert DECLARATION_FORM in text, text
    assert "{output:" in text, text
    for word in ("set", "put", "append", "outputs", "state_effects", "context_policy"):
        assert _word(word, text), word


def test_stage_text_states_the_put_and_append_key_rule() -> None:
    sentence = _sentence_holding(_instructions(), "put")
    plain = _plain(sentence)
    for word in ("append", "key", "actor", "set"):
        assert _word(word, plain), (word, sentence)


def test_stage_text_states_the_predicate_limit() -> None:
    text = _plain(_instructions())
    lowered = text.lower()
    assert "record.<field>" in text, text
    assert "arithmetic" in lowered, text
    assert "two paths" in lowered, text
    # The predicate grammar is the rule grammar's: its operators and combinators.
    assert "all | any | not" in text, text


# --- criterion 5: the needs-code statement is kept and narrowed ---------------------


@pytest.mark.parametrize("phrase", NEEDS_CODE_PHRASES)
def test_stage_text_keeps_each_needs_code_phrase(phrase: str) -> None:
    assert phrase in _instructions().lower()


def _needs_code_sentences() -> list[str]:
    return [s for s in _sentences(_instructions()) if "needs code" in s.lower()]


def test_the_needs_code_sentence_names_what_operations_cannot_express() -> None:
    sentences = _needs_code_sentences()
    assert sentences, _instructions()
    matching = [
        s
        for s in sentences
        if all(
            phrase in s.lower()
            for phrase in ("sampling per pair", "arithmetic", "derived field", "union")
        )
    ]
    assert matching, sentences


def test_the_needs_code_sentence_names_neither_aggregating_nor_ranking() -> None:
    sentences = _needs_code_sentences()
    assert sentences, _instructions()
    for sentence in sentences:
        lowered = sentence.lower()
        assert "aggregating" not in lowered, sentence
        assert "ranking" not in lowered, sentence


def test_stage_text_sends_aggregating_and_ranking_to_the_operations() -> None:
    matching = [
        s
        for s in _sentences(_instructions())
        if "aggregating" in s.lower()
        and "ranking" in s.lower()
        and all(_word(op, _plain(s)) for op in ("route", "aggregate", "rank"))
    ]
    assert matching, _instructions()


# --- criterion 6: both drafting requests carry it -----------------------------------


@pytest.mark.parametrize("kind", ["evaluation", "draft"])
def test_openness_request_carries_the_operations_offer(service: GenesisService, kind: str) -> None:
    request = _flat(_requests(service, "openness")[kind])
    text = _instructions()
    for marker in (CORE_MARKER, AGGREGATE_MARKER):
        segment = _list_segment(text, marker)
        assert segment in request, segment
    assert "parameters.operations" in request
    assert "result:" in request
    for anchor, words in (
        ("aggregates", ("name", "op", "field")),
        ("order_by", ("field", "direction")),
    ):
        sentences = _sentences_holding_all(text, anchor, words)
        assert sentences, anchor
        assert any(sentence in request for sentence in sentences), anchor
    plain = _plain(request)
    assert WRITE_FORM in plain
    assert DECLARATION_FORM in plain


# --- criterion 7: the refusal returns None for operations (pin) ---------------------

ARTIFACT = SCOPE.OUTPUT["artifact_type"]

RANK_OPERATIONS: dict[str, Any] = {
    "mode": "operations",
    "parameters": {
        "operations": [
            {
                "id": "top",
                "op": "rank",
                "from": "state.posts",
                "order_by": [{"field": "score", "direction": "desc"}],
                "k": 3,
                "writes": [{"output": ARTIFACT}, {"state": "leaders", "op": "set"}],
            }
        ]
    },
}


def _operations_process(pid: str = "rank-posts") -> dict[str, Any]:
    process = SCOPE._process(pid, RANK_OPERATIONS, outputs=True)
    process["state_effects"] = [{"field": "leaders", "op": "set"}]
    return process


def test_the_guided_refusal_returns_none_for_an_operations_process() -> None:
    from genesis.elicitation import _guided_executor_refusal

    process = _operations_process()
    assert process["outputs"] and process["state_effects"]
    assert _guided_executor_refusal(process) is None


@pytest.mark.parametrize("mode", ["computational", "stochastic"])
def test_the_guided_refusal_still_refuses_code_bound_modes(mode: str) -> None:
    from genesis.elicitation import _guided_executor_refusal

    executor = SCOPE.COMPUTATIONAL if mode == "computational" else SCOPE.STOCHASTIC
    process = SCOPE._process(f"{mode}-rule", executor, outputs=True, effects=True)
    assert _guided_executor_refusal(process)


# --- criterion 8: the guided preview (pin) ------------------------------------------


@pytest.fixture
def guided_service(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[GenesisService]:
    """The scripted service of ``tests/test_guided_scope_stated.py``; no provider call."""
    monkeypatch.setattr("genesis.service.OpenAICompatibleProvider", SCOPE._ScriptedProvider)
    genesis = GenesisService(tmp_path / "workspace")
    genesis.create_model_profile(
        {
            "id": "assistant",
            "provider": "openai-compatible",
            "base_url": "https://example.test/v1",
            "model": "m",
            "api_key_env": "GENESIS_FAKE_KEY",
        }
    )
    genesis.create_specification({"id": "stage-study", "title": "Start", "description": "draft"})
    try:
        yield genesis
    finally:
        genesis.close()


def test_a_guided_operations_process_has_no_guided_refusal(
    guided_service: GenesisService,
) -> None:
    sid = SCOPE._at_openness_with_draft(guided_service)
    SCOPE._set_processes(guided_service, sid, [_operations_process()])
    errors = SCOPE._preview_errors(guided_service, sid)
    assert SCOPE._guided(errors) == [], errors


@pytest.mark.parametrize("mode", ["computational", "stochastic"])
def test_only_the_code_bound_process_beside_an_operations_process_is_refused(
    guided_service: GenesisService, mode: str
) -> None:
    executor = SCOPE.COMPUTATIONAL if mode == "computational" else SCOPE.STOCHASTIC
    sid = SCOPE._at_openness_with_draft(guided_service)
    SCOPE._set_processes(
        guided_service,
        sid,
        [_operations_process(), SCOPE._process(f"{mode}-rule", executor, outputs=True)],
    )
    guided = SCOPE._guided(SCOPE._preview_errors(guided_service, sid))
    assert len(guided) == 1, guided
    assert f"{mode}-rule" in guided[0]["message"], guided
    assert "rank-posts" not in guided[0]["message"], guided
    assert "rank-posts" not in str(guided[0].get("path", "")), guided


# --- criterion 9: the agent session (pin) -------------------------------------------


def test_an_agent_session_refuses_only_the_unbound_computational_process(tmp_path: Path) -> None:
    from genesis.elicitation import (
        WorkflowRegistry,
        guided_needs_study_code_issues,
        known_checklist_ids,
    )

    package = tmp_path / "package"
    package.mkdir()
    base = {"schema_version": "1.0", "study_id": "agent-operations-study"}
    computational = {
        "id": "score-posts",
        "executor": {
            "mode": "computational",
            "parameters": {"entry_point": "package:study_code:score"},
        },
        "context_policy": "public",
        "outputs": [dict(SCOPE.OUTPUT)],
    }
    processes = [_operations_process(), computational]
    (package / "openness.yaml").write_text(
        yaml.safe_dump({**base, "processes": processes}, sort_keys=False)
    )
    (package / "protocol.yaml").write_text(
        yaml.safe_dump({**base, "time_model": {"type": "rounds", "start": 0, "end": 2}})
    )
    workflow = WorkflowRegistry(WORKFLOWS, checklist_ids=known_checklist_ids()).get(
        "three-layer-study"
    )
    issues = guided_needs_study_code_issues(
        package, workflow=workflow, stage=workflow.stage("openness"), agent_session=True
    )
    assert len(issues) == 1, issues
    assert issues[0]["path"] == "openness.processes.score-posts.executor", issues


# --- criterion 10: a draft written to the text is approved --------------------------

# Every key and nested form below is one criteria 1 to 4 require the text to state.
WHOLE_RUN: dict[str, Any] = {
    "id": "leaderboard",
    "context_policy": "public",
    "executor": {
        "mode": "operations",  # criterion 1: mode: operations
        "parameters": {
            "operations": [  # criterion 1: parameters.operations, an ordered list
                {
                    "id": "totals",  # criterion 1: the optional id
                    "op": "aggregate",  # criterion 2: core operations
                    "from": "state.posts",  # criterion 3: aggregate from
                    # criterion 4: where on record.<field> with a rule operator
                    "where": {"path": "record.kind", "op": "eq", "value": "post"},
                    "group_by": "author",  # criterion 3: group_by, a dotted path
                    "aggregates": [  # criterion 3: {name, op, field}
                        {"name": "posts", "op": "count"},  # count takes no field
                        {"name": "reach", "op": "sum", "field": "views"},  # criterion 2
                    ],
                },
                {
                    "id": "top",
                    "op": "rank",
                    "from": "result:totals",  # criterion 1: result:<id>
                    "order_by": [  # criterion 3: {field, direction}, asc or desc
                        {"field": "reach", "direction": "desc"},
                        {"field": "key", "direction": "asc"},
                    ],
                    "k": 3,  # criterion 3: k, a positive integer
                    "writes": [  # criterion 4: the two write forms
                        {"output": ARTIFACT},  # {output: <artifact_type>}
                        {"state": "leaders", "op": "set"},  # {state, op, key}, set takes no key
                    ],
                },
            ]
        },
    },
    "outputs": [dict(SCOPE.OUTPUT)],  # criterion 4: the output is declared in outputs
    # criterion 4: the declaration {field, op, key} matches the state write
    "state_effects": [{"field": "leaders", "op": "set"}],
}

PER_ACTOR: dict[str, Any] = {
    "id": "route-feed",
    "context_policy": "public",
    "actors": {"ids": ["reader-1", "reader-2"]},  # criterion 3: route needs one acting actor
    "executor": {
        "mode": "operations",
        "parameters": {
            "operations": [
                {
                    "id": "feed",
                    "op": "route",
                    "from": "state.posts",  # criterion 3: route from
                    "item_key": "id",  # criterion 3: item_key
                    "select": ["id", "author"],  # criterion 3: optional select
                    "relation": {  # criterion 3: relation {from, keyed_by, id_field, list_field}
                        "from": "state.follows",
                        "keyed_by": "actor",
                        "id_field": "reader",
                        "list_field": "authors",
                    },
                    "writes": [{"output": ARTIFACT}],  # criterion 4: a declared output
                }
            ]
        },
    },
    "outputs": [dict(SCOPE.OUTPUT)],
}

OFFERED_PROCESSES = (WHOLE_RUN, PER_ACTOR)


def _operation_entries(entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [entry for entry in entries if str(entry.get("code", "")).startswith("OPERATION_")]


def test_a_guided_draft_written_to_the_offer_is_approved_at_openness(
    guided_service: GenesisService,
) -> None:
    sid = SCOPE._at_openness_with_draft(guided_service)
    SCOPE._set_processes(guided_service, sid, [copy.deepcopy(p) for p in OFFERED_PROCESSES])
    validation = guided_service.preview_elicitation_stage(sid)["pending_preview"]["validation"]

    assert _operation_entries(validation["errors"]) == [], validation["errors"]
    assert SCOPE._guided(validation["errors"]) == [], validation["errors"]
    for warning in _operation_entries(validation["warnings"]):
        assert warning["message"].endswith(DEFERRED), warning

    approved = guided_service.approve_elicitation_stage(sid, approved_by="researcher")
    assert approved["stages"]["openness"]["status"] == "approved"
    assert approved["current_stage"] == "theory"


def _declared_package(root: Path) -> Path:
    """A package whose domain declares the states read and written, and the reads."""
    source = root / "pkg"
    source.mkdir(parents=True)
    base = {"schema_version": "1.0", "study_id": "operations-offer-study"}
    processes = []
    for offered in OFFERED_PROCESSES:
        process = copy.deepcopy(offered)
        process["context_policy"] = "ctx"
        process["trigger"] = {"phase": 1, "repeat": True}
        processes.append(process)
    documents: dict[str, dict[str, Any]] = {
        "study": {"title": "operations offer study"},
        "theory": {"theory_family": "exploratory"},
        "domain": {
            "states": [
                {"id": "posts", "value_type": "array", "initial": []},
                {"id": "follows", "value_type": "array", "initial": []},
                {"id": "leaders", "value_type": "array", "initial": []},
            ],
            "artifacts": [{"id": ARTIFACT}],
            "visibility": [{"id": "ctx", "allow": ["state.posts", "state.follows"]}],
        },
        "protocol": {"time_model": {"type": "rounds", "start": 0, "end": 1}},
        "outcomes": {"outcomes": []},
        "models": {"models": []},
        "openness": {"processes": processes},
    }
    for name, value in documents.items():
        (source / f"{name}.yaml").write_text(yaml.safe_dump({**base, **value}, sort_keys=False))
    (source / "schemas").mkdir()
    (source / "schemas" / f"{SCOPE.OUTPUT['schema_ref']}.yaml").write_text("type: array\n")
    return source


def test_the_offered_processes_meet_the_compile_checks_once_the_domain_declares_them(
    tmp_path: Path,
) -> None:
    from genesis.compiler import StudyCompiler, _validate_operations_processes

    loaded = StudyCompiler(_declared_package(tmp_path))._load()
    assert _validate_operations_processes(loaded) == []


# --- criterion 12: the README -------------------------------------------------------


def _readme() -> str:
    return README.read_text()


def _flat_lines_starting(text: str, prefix: str) -> list[str]:
    return [_flat(line) for line in text.splitlines() if line.strip().startswith(prefix)]


def test_the_readme_lists_operations_among_the_closed_modes() -> None:
    (line,) = _flat_lines_starting(_readme(), "- `openness.yaml`")
    closed = line.split("closed", 1)[1]
    assert "`operations`" in closed, line


def _rule_and_state_transition_paragraph() -> str:
    found = _flat_lines_starting(
        _readme(), "`rule` and `state-transition` return each state they write whole"
    )
    assert len(found) == 1, found
    return found[0]


def test_the_executor_guide_sends_routing_aggregating_and_ranking_to_operations() -> None:
    paragraph = _rule_and_state_transition_paragraph()
    sentences = re.split(r"(?<=[.:])\s+(?=[A-Z`])", paragraph)
    offered = [
        s
        for s in sentences
        if "`operations`" in s
        and "relation" in s.lower()
        and "aggregat" in s.lower()
        and "rank" in s.lower()
    ]
    assert offered, sentences
    sampling = [s for s in sentences if "sampl" in s.lower() and "per pair" in s.lower()]
    assert any("code" in s.lower() for s in sampling), sentences
    # The guide's existing phrases stay (test_the_guide_says_which_rules_need_code).
    lowered = paragraph.lower()
    for phrase in ("loop over actors", "aggregate", "rank", "sample per pair"):
        assert phrase in lowered, phrase


def _guided_openness_paragraph() -> str:
    part_two = _readme().split("# Part 2", 1)[1]
    found = _flat_lines_starting(part_two, "At the openness stage, approval also refuses")
    assert len(found) == 1, found
    return found[0]


def test_the_guided_paragraph_counts_operations_among_the_built_executors() -> None:
    paragraph = _guided_openness_paragraph()
    built = paragraph.split("Executors the package builds itself", 1)[1].split("are not refused")[0]
    assert "`operations`" in built, built


def test_the_guided_paragraph_says_the_stage_text_offers_operations() -> None:
    paragraph = _guided_openness_paragraph()
    sentences = re.split(r"(?<=\.)\s+(?=[A-Z`])", paragraph)
    offer = [s for s in sentences if s.startswith("The openness stage text offers")]
    assert len(offer) == 1, sentences
    sentence = offer[0]
    for executor in ("`rule`", "`state-transition`", "`operations`"):
        assert executor in sentence, (executor, sentence)
    lowered = sentence.lower()
    assert "sampling per pair" in lowered, sentence
    # What the sentence says needs code names neither aggregating nor ranking.
    assert "code" in lowered, sentence
    needs_code = lowered[lowered.index("code") :]
    assert "aggregating" not in needs_code, sentence
    assert "ranking" not in needs_code, sentence
