"""Issue #257: a domain update must fit its state and the effect that performs it.

Finding X of the 2026-12-07 guided recheck: the domain draft wrote a stated
repost count as ``{state: posts, op: increment, declared_by: user-act}`` while
``posts`` is an ``array`` and ``user-act``'s only effect on it is ``append``.
The package compiled: ``_validate_domain_updates`` matched an update to an effect
by the state name alone and read neither ``op`` nor ``value_type``.

Two independent refusals now apply to every ``domain.updates`` entry:

* ``DOMAIN_UPDATE_TYPE_INVALID`` -- the op cannot apply to the state's declared
  ``value_type`` (the ``MODEL_EFFECT_VALUE_TYPES`` table; ``set`` and ops the
  table does not list fit any type; an ``append`` on an ``object``/``json``
  state is accepted only when the declaring process's ``append`` effect on it
  is keyed);
* ``DOMAIN_UPDATE_UNPERFORMED`` -- the ``declared_by`` process has no state
  effect on the state with the same op (a bare-field effect is a ``set``).

Every case goes through ``StudyCompiler(...).compile(...)`` on a copy of
``tests/golden_studies/clickbait_mini`` in ``tmp_path``, or through the guided
service calls on an in-memory variant of the heatwave golden conversation, as
``tests/test_domain_update_performed.py`` drives it. No checked-in fixture is
changed.
"""

from __future__ import annotations

import copy
import importlib.util
import re
import shutil
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
import yaml  # type: ignore[import-untyped]

from genesis.compiler import StudyCompiler, ValidationIssue

REPO = Path(__file__).resolve().parents[1]
MINI = REPO / "tests" / "golden_studies" / "clickbait_mini"
TYPE_CODE = "DOMAIN_UPDATE_TYPE_INVALID"
UNPERFORMED = "DOMAIN_UPDATE_UNPERFORMED"
SPECIFICATIONS = REPO / "genesis-workspace" / ".genesis" / "specifications"
EDITED_PACKAGES = ("clickbait-2x2-v6", "clickbait-2x2-v5-full", "clickbait-2x2-v5-smoke")
TEMPLATE = REPO / "workflows" / "three-layer-study" / "templates" / "domain.yaml"

# clickbait_mini declares three updates, so an appended one has index 3.
APPENDED = 3


def _load_test_module(name: str) -> ModuleType:
    """Load a sibling test module, so its helpers are the same ones."""
    path = Path(__file__).with_name(f"{name}.py")
    spec = importlib.util.spec_from_file_location(f"_update_op_checked_{name}", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


HEATWAVE = _load_test_module("test_heatwave_guided_session_wires")


# --- helpers ------------------------------------------------------------------------


def _mini(tmp_path: Path) -> Path:
    package = tmp_path / "pkg"
    shutil.copytree(MINI, package)
    return package


def _edit(package: Path, name: str) -> tuple[dict[str, Any], Path]:
    path = package / f"{name}.yaml"
    return yaml.safe_load(path.read_text()), path


def _save(document: dict[str, Any], path: Path) -> None:
    path.write_text(yaml.safe_dump(document, sort_keys=False))


def _add_states(package: Path, states: list[dict[str, Any]]) -> None:
    document, path = _edit(package, "domain")
    document["states"].extend(states)
    _save(document, path)


def _append_updates(package: Path, updates: list[dict[str, Any]]) -> None:
    document, path = _edit(package, "domain")
    document["updates"].extend(updates)
    _save(document, path)


def _set_updates(package: Path, updates: list[dict[str, Any]]) -> None:
    document, path = _edit(package, "domain")
    document["updates"] = updates
    _save(document, path)


def _set_effects(package: Path, process_id: str, effects: list[Any]) -> None:
    document, path = _edit(package, "openness")
    found = False
    for process in document["processes"]:
        if process["id"] == process_id:
            process["state_effects"] = effects
            found = True
    assert found, process_id
    _save(document, path)


def _compile_issues(package: Path, output: Path) -> list[Any]:
    """The compile's errors, or an empty list when it builds."""
    try:
        StudyCompiler(package).compile(output)
    except ValidationIssue as refused:
        return list(refused.issues)
    return []


def _dotted(pointer: str) -> str:
    return pointer.lstrip("/").replace("/", ".")


def _coded(issues: list[Any], code: str) -> list[Any]:
    return [issue for issue in issues if issue.code == code]


def _at(issues: list[Any], index: int) -> list[Any]:
    """The issues whose path is ``domain.updates.<index>``."""
    return [issue for issue in issues if _dotted(issue.json_pointer) == f"domain.updates.{index}"]


def _domain_update_codes(issues: list[Any], index: int) -> list[str]:
    return [
        issue.code for issue in _at(issues, index) if str(issue.code).startswith("DOMAIN_UPDATE_")
    ]


def _names_index(message: str, index: int) -> bool:
    return re.search(rf"(?<![\d.]){index}(?!\d)", message) is not None or (
        f"domain.updates.{index}" in message
    )


def _show(issues: list[Any]) -> list[tuple[str, str, str]]:
    return [(issue.code, issue.json_pointer, issue.message) for issue in issues]


def _recheck_package(tmp_path: Path) -> Path:
    """clickbait_mini with the 2026-12-07 ``user-act`` and its ``posts`` increment.

    ``posts`` is an ``array``; ``user-act``'s only state effect is
    ``{field: posts, op: append}``; the domain declares
    ``{state: posts, op: increment, declared_by: user-act}``.
    """
    package = _mini(tmp_path)
    _add_states(package, [{"id": "posts", "value_type": "array", "initial": []}])
    _append_updates(package, [{"state": "posts", "op": "increment", "declared_by": "user-act"}])
    openness, openness_path = _edit(package, "openness")
    update_relations = next(
        process for process in openness["processes"] if process["id"] == "update-relations"
    )
    user_act = copy.deepcopy(update_relations)
    user_act["id"] = "user-act"
    user_act["dependencies"] = {"after": ["update-relations"]}
    user_act["executor"] = {
        "mode": "state-transition",
        "parameters": {"operations": [{"op": "append", "state": "posts", "value": {"x": 1}}]},
    }
    user_act["state_effects"] = [{"field": "posts", "op": "append"}]
    openness["processes"].append(user_act)
    _save(openness, openness_path)
    return package


# --- criterion 1: an op its state's type cannot hold is refused -------------------------

# (state, value_type, op): ``follows`` is an array and ``creator-memory`` an object
# in clickbait_mini.
INVALID = [
    pytest.param("follows", "array", "increment", id="increment-on-array"),
    pytest.param("creator-memory", "object", "increment", id="increment-on-object"),
    pytest.param("creator-memory", "object", "append", id="unkeyed-append-on-object"),
    pytest.param("follows", "array", "put", id="put-on-array"),
]


@pytest.mark.parametrize("declared", ["declared-by", "no-declared-by"])
@pytest.mark.parametrize(("state", "value_type", "op"), INVALID)
def test_an_update_op_its_state_type_cannot_hold_is_refused(
    tmp_path: Path, state: str, value_type: str, op: str, declared: str
) -> None:
    package = _mini(tmp_path)
    update: dict[str, Any] = {"state": state, "op": op}
    if declared == "declared-by":
        update["declared_by"] = "update-relations"
        if op == "append":
            # The process's append on the object state is unkeyed.
            _set_effects(
                package,
                "update-relations",
                [
                    {"field": "follows", "op": "add-relation"},
                    {"field": "creator-memory", "op": "set"},
                    {"field": "creator-memory", "op": "append"},
                ],
            )
    _append_updates(package, [update])
    issues = _compile_issues(package, tmp_path / "build")
    refused = _coded(issues, TYPE_CODE)
    assert len(refused) == 1, _show(issues)
    [issue] = refused
    assert issue.severity == "error", issue
    assert _dotted(issue.json_pointer) == f"domain.updates.{APPENDED}", issue.json_pointer
    message = issue.message
    assert _names_index(message, APPENDED), message
    assert state in message, message
    assert op in message, message
    assert value_type in message, message


def test_each_ill_typed_update_gets_its_own_refusal(tmp_path: Path) -> None:
    package = _mini(tmp_path)
    _append_updates(
        package,
        [
            {"state": "follows", "op": "increment"},
            {"state": "creator-memory", "op": "set"},
            {"state": "revenue", "op": "increment", "declared_by": "apply-governance"},
            {"state": "follows", "op": "put"},
        ],
    )
    issues = _compile_issues(package, tmp_path / "build")
    refused = _coded(issues, TYPE_CODE)
    paths = sorted(_dotted(issue.json_pointer) for issue in refused)
    assert paths == ["domain.updates.3", "domain.updates.5", "domain.updates.6"], _show(issues)


# --- criterion 2: an op its state's type can hold is accepted ---------------------------

TYPED_STATES = [
    {"id": "tally", "value_type": "integer", "initial": 0},
    {"id": "score", "value_type": "number", "initial": 0.0},
    {"id": "ledger", "value_type": "object", "initial": {}},
    {"id": "blob", "value_type": "json", "initial": {}},
    {"id": "items", "value_type": "array", "initial": []},
]


@pytest.mark.parametrize(
    ("state", "op"),
    [
        pytest.param("tally", "increment", id="increment-on-integer"),
        pytest.param("score", "increment", id="increment-on-number"),
        pytest.param("ledger", "put", id="put-on-object"),
        pytest.param("blob", "put", id="put-on-json"),
        pytest.param("items", "append", id="append-on-array"),
    ]
    + [
        pytest.param(state["id"], op, id=f"{op}-on-{state['value_type']}")
        for op in ("set", "made-up")
        for state in TYPED_STATES
    ],
)
def test_an_update_op_its_state_type_can_hold_is_accepted(
    tmp_path: Path, state: str, op: str
) -> None:
    package = _mini(tmp_path)
    _add_states(package, copy.deepcopy(TYPED_STATES))
    _append_updates(package, [{"state": state, "op": op}])
    issues = _compile_issues(package, tmp_path / "build")
    assert _coded(issues, TYPE_CODE) == [], _show(issues)
    assert _domain_update_codes(issues, APPENDED) == [], _show(issues)


@pytest.mark.parametrize("value_type", ["object", "json"])
def test_an_append_update_its_process_performs_keyed_is_accepted(
    tmp_path: Path, value_type: str
) -> None:
    package = _mini(tmp_path)
    _add_states(package, [{"id": "ledger", "value_type": value_type, "initial": {}}])
    _set_effects(
        package,
        "update-relations",
        [
            {"field": "follows", "op": "add-relation"},
            {"field": "creator-memory", "op": "set"},
            {"field": "ledger", "op": "append", "key": "actor"},
        ],
    )
    _append_updates(
        package, [{"state": "ledger", "op": "append", "declared_by": "update-relations"}]
    )
    issues = _compile_issues(package, tmp_path / "build")
    assert _coded(issues, TYPE_CODE) == [], _show(issues)
    assert _domain_update_codes(issues, APPENDED) == [], _show(issues)


@pytest.mark.parametrize("value_type", ["object", "json"])
def test_an_append_update_its_process_performs_unkeyed_is_refused(
    tmp_path: Path, value_type: str
) -> None:
    """The contrast to the keyed case: the same update, the effect without a key."""
    package = _mini(tmp_path)
    _add_states(package, [{"id": "ledger", "value_type": value_type, "initial": {}}])
    _set_effects(
        package,
        "update-relations",
        [
            {"field": "follows", "op": "add-relation"},
            {"field": "creator-memory", "op": "set"},
            {"field": "ledger", "op": "append"},
        ],
    )
    _append_updates(
        package, [{"state": "ledger", "op": "append", "declared_by": "update-relations"}]
    )
    issues = _compile_issues(package, tmp_path / "build")
    refused = _at(_coded(issues, TYPE_CODE), APPENDED)
    assert len(refused) == 1, _show(issues)
    assert value_type in refused[0].message, refused[0].message


# --- criterion 3: the op must be one the process performs on the state -----------------


def test_a_set_update_on_a_state_its_process_only_puts_is_refused(tmp_path: Path) -> None:
    package = _mini(tmp_path)
    # creator-memory (object) is updated with ``set`` (index 1); the process puts it.
    _set_effects(
        package,
        "update-relations",
        [
            {"field": "follows", "op": "add-relation"},
            {"field": "creator-memory", "op": "put"},
        ],
    )
    issues = _compile_issues(package, tmp_path / "build")
    refused = _coded(issues, UNPERFORMED)
    assert len(refused) == 1, _show(issues)
    [issue] = refused
    assert _dotted(issue.json_pointer) == "domain.updates.1", issue.json_pointer
    message = issue.message
    assert _names_index(message, 1), message
    assert "update-relations" in message, message
    assert "creator-memory" in message, message
    assert "set" in message, message
    assert "put" in message, message
    assert _coded(issues, TYPE_CODE) == [], _show(issues)


def test_an_update_op_the_process_does_not_perform_is_refused(tmp_path: Path) -> None:
    """The case the old state-only match accepted: append where the process add-relations."""
    package = _mini(tmp_path)
    _append_updates(
        package, [{"state": "follows", "op": "append", "declared_by": "update-relations"}]
    )
    issues = _compile_issues(package, tmp_path / "build")
    refused = _at(_coded(issues, UNPERFORMED), APPENDED)
    assert len(refused) == 1, _show(issues)
    message = refused[0].message
    assert _names_index(message, APPENDED), message
    assert "update-relations" in message, message
    assert "follows" in message, message
    assert "append" in message, message
    assert "add-relation" in message, message
    # append fits an array: only the op match refuses it.
    assert _coded(issues, TYPE_CODE) == [], _show(issues)


def test_an_unknown_update_op_the_process_does_not_perform_is_refused(tmp_path: Path) -> None:
    package = _mini(tmp_path)
    _append_updates(
        package, [{"state": "creator-memory", "op": "made-up", "declared_by": "update-relations"}]
    )
    issues = _compile_issues(package, tmp_path / "build")
    refused = _at(_coded(issues, UNPERFORMED), APPENDED)
    assert len(refused) == 1, _show(issues)
    message = refused[0].message
    assert _names_index(message, APPENDED), message
    assert "update-relations" in message, message
    assert "creator-memory" in message, message
    assert "made-up" in message, message
    assert "set" in message, message
    # An op the table does not list fits any type.
    assert _coded(issues, TYPE_CODE) == [], _show(issues)


def test_an_unknown_update_op_the_process_performs_is_not_refused(tmp_path: Path) -> None:
    package = _mini(tmp_path)
    _set_effects(
        package,
        "update-relations",
        [
            {"field": "follows", "op": "add-relation"},
            {"field": "creator-memory", "op": "set"},
            {"field": "creator-memory", "op": "made-up"},
        ],
    )
    _append_updates(
        package, [{"state": "creator-memory", "op": "made-up", "declared_by": "update-relations"}]
    )
    issues = _compile_issues(package, tmp_path / "build")
    # Whether the effect itself is accepted is the effect validation's business.
    assert _domain_update_codes(issues, APPENDED) == [], _show(issues)


# --- criterion 4: an update its process performs with the same op is accepted ----------


def test_an_update_matching_one_of_several_effect_ops_is_accepted(tmp_path: Path) -> None:
    package = _mini(tmp_path)
    _set_effects(
        package,
        "update-relations",
        [
            {"field": "follows", "op": "remove-relation"},
            {"field": "follows", "op": "add-relation"},
            {"field": "creator-memory", "op": "set"},
        ],
    )
    issues = _compile_issues(package, tmp_path / "build")
    for index in range(3):
        assert _domain_update_codes(issues, index) == [], _show(issues)
    assert issues == [], _show(issues)


def test_a_set_update_its_process_performs_by_an_opless_effect_is_accepted(tmp_path: Path) -> None:
    """An effect without an op is a ``set`` at runtime, so it performs a ``set`` update.

    The issue's bare field name (a plain string) is refused by the
    ``OpennessSpec`` schema before compile reaches the domain checks, so the
    reachable form, ``{field: <state>}`` with no ``op``, stands for it; the
    runtime and ``declared_ops`` read both as ``set``.
    """
    package = _mini(tmp_path)
    _set_effects(
        package,
        "update-relations",
        [{"field": "follows", "op": "add-relation"}, {"field": "creator-memory"}],
    )
    issues = _compile_issues(package, tmp_path / "build")
    assert _domain_update_codes(issues, 1) == [], _show(issues)
    assert _coded(issues, UNPERFORMED) == [], _show(issues)


def test_an_opless_effect_does_not_perform_a_put_update(tmp_path: Path) -> None:
    package = _mini(tmp_path)
    _set_effects(
        package,
        "update-relations",
        [{"field": "follows", "op": "add-relation"}, {"field": "creator-memory"}],
    )
    _set_updates(
        package,
        [
            {"state": "follows", "op": "add-relation", "declared_by": "update-relations"},
            {"state": "creator-memory", "op": "put", "declared_by": "update-relations"},
            {"state": "revenue", "op": "set", "declared_by": "apply-governance"},
        ],
    )
    issues = _compile_issues(package, tmp_path / "build")
    refused = _at(_coded(issues, UNPERFORMED), 1)
    assert len(refused) == 1, _show(issues)
    assert "put" in refused[0].message and "set" in refused[0].message, refused[0].message


def test_the_golden_study_raises_no_domain_update_error(tmp_path: Path) -> None:
    package = _mini(tmp_path)
    assert _compile_issues(package, tmp_path / "build") == []


# --- criterion 5: the existing refusals keep their behaviour ---------------------------


def test_an_update_on_a_state_its_process_does_not_touch_is_still_refused(
    tmp_path: Path,
) -> None:
    package = _mini(tmp_path)
    _set_effects(package, "update-relations", [{"field": "follows", "op": "add-relation"}])
    issues = _compile_issues(package, tmp_path / "build")
    refused = _coded(issues, UNPERFORMED)
    assert len(refused) == 1, _show(issues)
    [issue] = refused
    assert _dotted(issue.json_pointer) == "domain.updates.1", issue.json_pointer
    assert "update-relations" in issue.message, issue.message
    assert "creator-memory" in issue.message, issue.message
    # Issue #264: the message names the update's index and its requested op.
    assert "update 1 " in issue.message, issue.message
    assert "'set'" in issue.message, issue.message


def test_a_declared_by_naming_no_process_is_still_refused(tmp_path: Path) -> None:
    package = _mini(tmp_path)
    _append_updates(
        package, [{"state": "creator-memory", "op": "set", "declared_by": "ghost-process"}]
    )
    issues = _compile_issues(package, tmp_path / "build")
    refused = _coded(issues, UNPERFORMED)
    assert len(refused) == 1, _show(issues)
    [issue] = refused
    assert _dotted(issue.json_pointer) == f"domain.updates.{APPENDED}", issue.json_pointer
    assert "ghost-process" in issue.message, issue.message
    assert "creator-memory" in issue.message, issue.message
    # Issue #264: the message names the update's index and its requested op.
    assert f"update {APPENDED} " in issue.message, issue.message
    assert "'set'" in issue.message, issue.message


# --- criterion 6: the 2026-12-07 case -------------------------------------------------


def test_the_recheck_counter_on_a_list_gets_both_refusals(tmp_path: Path) -> None:
    """The regression: on dev at 034c19d this package compiled."""
    package = _recheck_package(tmp_path)
    issues = _compile_issues(package, tmp_path / "build")
    codes = sorted(_domain_update_codes(issues, APPENDED))
    assert codes == [TYPE_CODE, UNPERFORMED], _show(issues)
    [ill_typed] = _at(_coded(issues, TYPE_CODE), APPENDED)
    assert "posts" in ill_typed.message and "increment" in ill_typed.message, ill_typed.message
    assert "array" in ill_typed.message, ill_typed.message
    [unperformed] = _at(_coded(issues, UNPERFORMED), APPENDED)
    message = unperformed.message
    assert "user-act" in message and "posts" in message, message
    assert "increment" in message and "append" in message, message


# --- criterion 7: the guided domain preview and approval ------------------------------

RECHECK_UPDATE = {"state": "posts", "op": "increment", "declared_by": "user-act"}


def _with_recheck_updates(fixture: dict[str, Any]) -> dict[str, Any]:
    """The domain draft with its updates replaced by the 2026-12-07 increment."""
    data = copy.deepcopy(fixture)
    replaced = 0
    for operation in data["stages"]["domain"]["draft"]:
        if operation["path"] == "/domain/updates":
            operation["value"] = [dict(RECHECK_UPDATE)]
            replaced += 1
    assert replaced == 1, "the fixture's domain draft declares updates once"
    states = [
        state
        for operation in data["stages"]["domain"]["draft"]
        if operation["path"] == "/domain/states"
        for state in operation["value"]
    ]
    assert {"id": "posts", "value_type": "array", "initial": []} in states, states
    return data


def _drive_to_domain_preview(
    tmp_path: Path,
) -> tuple[Any, dict[str, Any], dict[str, Any], str]:
    before = HEATWAVE.FIXTURE.read_text()
    fixture = _with_recheck_updates(yaml.safe_load(before))
    service = HEATWAVE._service(tmp_path)
    provider = HEATWAVE.HeatwaveProvider(fixture)
    service._elicitation_provider = (  # type: ignore[method-assign]
        lambda _profile_id, **_kwargs: provider
    )
    session, _attempts, preview = HEATWAVE._drive(service, fixture, stop_stage="domain")
    assert preview is not None
    return service, session, preview, before


def test_the_domain_preview_reports_both_refusals(tmp_path: Path) -> None:
    service, _session, preview, before = _drive_to_domain_preview(tmp_path)
    try:
        errors = preview["validation"]["errors"]
        codes = {issue["code"] for issue in errors}
        assert {TYPE_CODE, UNPERFORMED} <= codes, errors
        for issue in errors:
            if issue["code"] in {TYPE_CODE, UNPERFORMED}:
                assert "posts" in str(issue["message"]), issue
                assert "increment" in str(issue["message"]), issue
                if "dependency_section" in issue:
                    assert issue["dependency_section"] == "domain", issue
    finally:
        service.close()
    assert HEATWAVE.FIXTURE.read_text() == before


def test_the_domain_approval_is_refused_on_the_recheck_update(tmp_path: Path) -> None:
    service, session, _preview, before = _drive_to_domain_preview(tmp_path)
    specification_id = str(session["specification_id"])
    try:
        version_before = service.get_specification(specification_id)["version"]
        with pytest.raises(ValueError) as refused:
            service.approve_elicitation_stage(session["session_id"], approved_by="researcher")
        text = str(refused.value)
        assert text.startswith("SPECIFICATION_INVALID"), text
        assert TYPE_CODE in text, text
        assert UNPERFORMED in text, text
        after = service.get_elicitation(session["session_id"])
        assert after["stages"]["domain"]["status"] != "approved"
        assert after["status"] != "completed"
        assert service.get_specification(specification_id)["version"] == version_before
    finally:
        service.close()
    assert HEATWAVE.FIXTURE.read_text() == before


# --- criterion 8: the three edited workspace packages ---------------------------------


@pytest.mark.parametrize("name", EDITED_PACKAGES)
def test_the_distribute_update_on_feeds_declares_put(name: str) -> None:
    path = SPECIFICATIONS / name / "domain.yaml"
    if not path.is_file():
        pytest.skip(f"{path} is not present in this checkout")
    domain = yaml.safe_load(path.read_text())
    feeds = [
        update
        for update in domain.get("updates") or []
        if update.get("state") == "feeds" and update.get("declared_by") == "distribute"
    ]
    assert len(feeds) == 1, domain.get("updates")
    assert feeds[0]["op"] == "put", feeds[0]


@pytest.mark.parametrize("name", EDITED_PACKAGES)
def test_the_edited_package_compiles_without_error(tmp_path: Path, name: str) -> None:
    source = SPECIFICATIONS / name
    if not source.is_dir():
        pytest.skip(f"{source} is not present in this checkout")
    copy_of = tmp_path / name
    shutil.copytree(source, copy_of)
    issues = _compile_issues(copy_of, tmp_path / "build")
    assert issues == [], _show(issues)


# --- criterion 10: the template states the requirement --------------------------------


def test_the_template_comment_on_updates_states_the_op_and_type_requirement() -> None:
    lines = TEMPLATE.read_text().splitlines()
    start = next(index for index, line in enumerate(lines) if line.startswith("# updates:"))
    end = next(
        index
        for index in range(start + 1, len(lines))
        if re.match(r"#\s?[a-z_]+:\s*(#.*)?$", lines[index])
    )
    comment = " ".join(lines[start:end]).lower()
    assert "declared_by" in comment, comment
    # The effect must have the update's op ...
    assert re.search(r"same op|update'?s op|op of the update|matching op", comment), comment
    # ... and the op must fit the state's type.
    assert "value_type" in comment or "type" in comment.replace("value_type", ""), comment
    assert re.search(r"(fit|hold|appl)\w*[^.]*type|type[^.]*(fit|hold|allow)", comment), comment


# --- issue #264: every DOMAIN_UPDATE_UNPERFORMED message identifies its update ---------


def test_the_different_op_message_is_unchanged(tmp_path: Path) -> None:
    """Criterion 4: the different-op message is byte-identical to dev at 4c47775."""
    package = _mini(tmp_path)
    _append_updates(
        package, [{"state": "follows", "op": "append", "declared_by": "update-relations"}]
    )
    issues = _compile_issues(package, tmp_path / "build")
    [issue] = _at(_coded(issues, UNPERFORMED), APPENDED)
    assert issue.severity == "error", issue.severity
    assert issue.source_file == "domain.yaml", issue.source_file
    assert issue.message == (
        "DOMAIN_UPDATE_UNPERFORMED: update 3 on state 'follows' is declared by process "
        "'update-relations', which performs 'add-relation' on 'follows', not 'append'; "
        "no process performs the update as declared"
    ), issue.message


def test_the_type_invalid_message_is_unchanged(tmp_path: Path) -> None:
    """Criterion 4: the type message is byte-identical to dev at 4c47775."""
    package = _mini(tmp_path)
    _append_updates(package, [{"state": "follows", "op": "increment"}])
    issues = _compile_issues(package, tmp_path / "build")
    [issue] = _at(_coded(issues, TYPE_CODE), APPENDED)
    assert issue.severity == "error", issue.severity
    assert issue.source_file == "domain.yaml", issue.source_file
    assert issue.message.startswith(
        "DOMAIN_UPDATE_TYPE_INVALID: update 3 on state 'follows' uses op 'increment', which fits "
    ), issue.message
    assert issue.message.endswith(", not the state's value_type 'array'"), issue.message
