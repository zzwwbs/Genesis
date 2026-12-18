"""Issue #217: a declared domain update is performed, or the compile refuses it.

Finding Q of the 2026-12-04 guided recheck: the domain declared ``repost-counts``
and ``user-concern`` as updated by ``user-act``, while openness gave ``user-act``
one state effect, on ``posts``. The package compiled with two
``STATE_NEVER_WRITTEN`` warnings, and the study ran with a counter that never
moved.

An ``updates`` entry whose ``declared_by`` process declares no state effect on the
entry's ``state`` -- or names no openness process at all -- now fails compilation
with ``DOMAIN_UPDATE_UNPERFORMED``. Since issue #257 the match is on the state
and the op: an effect on the state with a different op does not perform the
update (``tests/test_domain_update_op_checked.py`` covers that rule). An entry
without ``declared_by`` is accepted as before, and ``STATE_NEVER_WRITTEN`` is
still reported.

The compile cases copy ``tests/golden_studies/clickbait_mini`` into ``tmp_path``
and edit the copy. The preview and approval cases drive an in-memory variant of
the heatwave golden conversation through the guided service calls, as
``tests/test_heatwave_guided_session_wires.py`` does. No checked-in fixture is
changed.
"""

from __future__ import annotations

import copy
import importlib.util
import shutil
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
import yaml  # type: ignore[import-untyped]

from genesis.assistant import StudyAssistant
from genesis.compiler import StudyCompiler, ValidationIssue

REPO = Path(__file__).resolve().parents[1]
MINI = REPO / "tests" / "golden_studies" / "clickbait_mini"
CODE = "DOMAIN_UPDATE_UNPERFORMED"
NEVER_WRITTEN = "STATE_NEVER_WRITTEN"


def _load_test_module(name: str) -> ModuleType:
    """Load a sibling test module, so its helpers are the same ones."""
    path = Path(__file__).with_name(f"{name}.py")
    spec = importlib.util.spec_from_file_location(f"_update_performed_{name}", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


HEATWAVE = _load_test_module("test_heatwave_guided_session_wires")
BINDING = _load_test_module("test_model_binding_checked")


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


def _set_updates(package: Path, updates: list[dict[str, Any]]) -> None:
    document, path = _edit(package, "domain")
    document["updates"] = updates
    _save(document, path)


def _set_effects(package: Path, process_id: str, effects: list[dict[str, Any]]) -> None:
    document, path = _edit(package, "openness")
    for process in document["processes"]:
        if process["id"] == process_id:
            process["state_effects"] = effects
    _save(document, path)


def _compile_issues(package: Path, output: Path) -> list[Any]:
    """The compile's errors, or an empty list when it builds."""
    try:
        StudyCompiler(package).compile(output)
    except ValidationIssue as refused:
        return list(refused.issues)
    return []


def _unperformed(issues: list[Any]) -> list[Any]:
    return [issue for issue in issues if issue.code == CODE]


def _dotted(pointer: str) -> str:
    return pointer.lstrip("/").replace("/", ".")


def _recheck_package(tmp_path: Path) -> Path:
    """clickbait_mini with the recheck's ``user-act`` and its three updates.

    ``user-act`` declares one state effect, ``{field: posts, op: append}``; the
    domain declares ``repost-counts`` (increment) and ``user-concern`` (put) by it
    as well as ``posts`` (append).
    """
    package = _mini(tmp_path)
    domain, domain_path = _edit(package, "domain")
    domain["states"].extend(
        [
            {"id": "posts", "value_type": "array", "initial": []},
            {"id": "repost-counts", "value_type": "object", "initial": {}},
            {"id": "user-concern", "value_type": "object", "initial": {}},
        ]
    )
    domain["updates"].extend(
        [
            {"state": "posts", "op": "append", "declared_by": "user-act"},
            {"state": "repost-counts", "op": "increment", "declared_by": "user-act"},
            {"state": "user-concern", "op": "put", "declared_by": "user-act"},
        ]
    )
    _save(domain, domain_path)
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


# --- criterion 1: the refusal -----------------------------------------------------------


def test_an_update_its_process_does_not_write_is_refused(tmp_path: Path) -> None:
    """The regression: before, this built with a STATE_NEVER_WRITTEN warning."""
    package = _mini(tmp_path)
    _set_effects(package, "update-relations", [{"field": "follows", "op": "add-relation"}])
    issues = _compile_issues(package, tmp_path / "build")
    refused = _unperformed(issues)
    assert len(refused) == 1, [(issue.code, issue.message) for issue in issues]
    [issue] = refused
    assert _dotted(issue.json_pointer).startswith("domain.updates"), issue.json_pointer
    assert "update-relations" in issue.message, issue.message
    assert "creator-memory" in issue.message, issue.message


def test_the_refusal_names_the_process_and_state_for_any_update_op(tmp_path: Path) -> None:
    package = _mini(tmp_path)
    _set_updates(
        package,
        [
            {"state": "follows", "op": "add-relation", "declared_by": "update-relations"},
            {"state": "creator-memory", "op": "set", "declared_by": "update-relations"},
            {"state": "revenue", "op": "increment", "declared_by": "update-relations"},
        ],
    )
    refused = _unperformed(_compile_issues(package, tmp_path / "build"))
    assert len(refused) == 1, [issue.message for issue in refused]
    [issue] = refused
    assert _dotted(issue.json_pointer).startswith("domain.updates"), issue.json_pointer
    assert "update-relations" in issue.message and "revenue" in issue.message, issue.message


# --- criterion 2: the recheck's case ---------------------------------------------------


def test_the_recheck_case_is_refused_once_per_unperformed_update(tmp_path: Path) -> None:
    package = _recheck_package(tmp_path)
    refused = _unperformed(_compile_issues(package, tmp_path / "build"))
    messages = [issue.message for issue in refused]
    assert len(refused) == 2, messages
    assert sum("repost-counts" in message for message in messages) == 1, messages
    assert sum("user-concern" in message for message in messages) == 1, messages
    assert all("user-act" in message for message in messages), messages
    # The ``posts`` update is performed: the two refusals are the other two
    # entries, so nothing is raised for it.
    for issue in refused:
        assert _dotted(issue.json_pointer).startswith("domain.updates"), issue.json_pointer


# --- criterion 3: a declared_by that names no process ---------------------------------


def test_a_declared_by_naming_no_process_is_refused(tmp_path: Path) -> None:
    package = _mini(tmp_path)
    document, path = _edit(package, "domain")
    document["updates"].append(
        {"state": "creator-memory", "op": "set", "declared_by": "ghost-process"}
    )
    _save(document, path)
    refused = _unperformed(_compile_issues(package, tmp_path / "build"))
    assert len(refused) == 1, [issue.message for issue in refused]
    [issue] = refused
    assert "ghost-process" in issue.message, issue.message
    assert "creator-memory" in issue.message, issue.message
    assert "no such process" in issue.message.lower(), issue.message


# --- criterion 4: a performed update is accepted when the ops match -------------------


def test_the_golden_study_raises_no_refusal(tmp_path: Path) -> None:
    package = _mini(tmp_path)
    assert _compile_issues(package, tmp_path / "build") == []


def test_a_performed_update_is_accepted_when_its_op_matches(tmp_path: Path) -> None:
    """Issue #257 replaced the state-only match: each update's op is one its process performs."""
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
    assert _unperformed(issues) == [], [issue.message for issue in issues]
    assert issues == [], [(issue.code, issue.message) for issue in issues]


def test_an_update_whose_op_its_process_does_not_perform_is_refused(tmp_path: Path) -> None:
    """The updates the state-only match accepted: each state has an effect, none with the op."""
    package = _mini(tmp_path)
    _set_updates(
        package,
        [
            {"state": "follows", "op": "append", "declared_by": "update-relations"},
            {"state": "creator-memory", "op": "put", "declared_by": "update-relations"},
            {"state": "revenue", "op": "made-up", "declared_by": "apply-governance"},
        ],
    )
    refused = _unperformed(_compile_issues(package, tmp_path / "build"))
    by_path = {_dotted(issue.json_pointer): issue.message for issue in refused}
    assert sorted(by_path) == [
        "domain.updates.0",
        "domain.updates.1",
        "domain.updates.2",
    ], by_path
    for path, (process, state, op, performed) in {
        "domain.updates.0": ("update-relations", "follows", "append", "add-relation"),
        "domain.updates.1": ("update-relations", "creator-memory", "put", "set"),
        "domain.updates.2": ("apply-governance", "revenue", "made-up", "set"),
    }.items():
        message = by_path[path]
        for word in (process, state, op, performed):
            assert word in message, (word, message)


# --- criterion 5: an entry without declared_by -----------------------------------------


@pytest.mark.parametrize("form", ["absent", "null"])
def test_an_update_without_declared_by_is_accepted(tmp_path: Path, form: str) -> None:
    package = _mini(tmp_path)
    document, path = _edit(package, "domain")
    # ``latent-strategies`` is written by no process; ``revenue`` is.
    for state in ("latent-strategies", "revenue"):
        entry: dict[str, Any] = {"state": state, "op": "set"}
        if form == "null":
            entry["declared_by"] = None
        document["updates"].append(entry)
    _save(document, path)
    issues = _compile_issues(package, tmp_path / "build")
    assert _unperformed(issues) == [], [issue.message for issue in issues]
    assert issues == [], [(issue.code, issue.message) for issue in issues]


# --- criterion 6: STATE_NEVER_WRITTEN is still reported --------------------------------


def test_state_never_written_is_reported_beside_the_refusal(tmp_path: Path) -> None:
    package = _recheck_package(tmp_path)
    report = StudyAssistant().inspect_package(package).as_dict()
    issues = report["issues"]
    errors = [issue for issue in issues if issue["code"] == CODE]
    assert len(errors) == 2, issues
    assert all(issue["severity"] == "error" for issue in errors), errors
    assert report["valid"] is False, report
    never_written = {
        _dotted(str(issue.get("json_pointer") or issue.get("path") or ""))
        for issue in issues
        if issue["code"] == NEVER_WRITTEN
    }
    assert "domain.states.repost-counts" in never_written, issues
    assert "domain.states.user-concern" in never_written, issues
    assert all(
        issue["severity"] == "warning" for issue in issues if issue["code"] == NEVER_WRITTEN
    ), issues


def test_state_never_written_still_reported_where_it_was(tmp_path: Path) -> None:
    """A state nothing writes, with no update naming it, keeps only its warning."""
    package = _mini(tmp_path)
    report = StudyAssistant().inspect_package(package).as_dict()
    codes = [issue["code"] for issue in report["issues"]]
    assert CODE not in codes, report["issues"]
    pointers = {
        _dotted(str(issue.get("json_pointer") or ""))
        for issue in report["issues"]
        if issue["code"] == NEVER_WRITTEN
    }
    assert "domain.states.latent-strategies" in pointers, report["issues"]


# --- criteria 7 and 8: the domain preview and approval ---------------------------------


def _drop_user_act_effects(fixture: dict[str, Any]) -> dict[str, Any]:
    """The openness draft without ``repost-counts`` and ``concern`` on ``user-act``.

    The domain draft keeps its ``updates``, which declare both by ``user-act``.
    """
    data = copy.deepcopy(fixture)
    for operation in data["stages"]["openness"]["draft"]:
        if operation["path"] != "/openness/processes":
            continue
        for process in operation["value"]:
            if process["id"] == "user-act":
                process["state_effects"] = [
                    effect
                    for effect in process["state_effects"]
                    if effect["field"] not in {"repost-counts", "concern"}
                ]
                assert process["state_effects"], process
    updates = [
        operation
        for operation in data["stages"]["domain"]["draft"]
        if operation["path"] == "/domain/updates"
    ]
    assert updates, "the fixture's domain draft declares updates"
    declared = {(entry["state"], entry.get("declared_by")) for entry in updates[0]["value"]}
    assert {("repost-counts", "user-act"), ("concern", "user-act")} <= declared, declared
    return data


def _drive_to_domain_preview(
    tmp_path: Path,
) -> tuple[Any, dict[str, Any], dict[str, Any], str]:
    before = HEATWAVE.FIXTURE.read_text()
    fixture = _drop_user_act_effects(yaml.safe_load(before))
    service = HEATWAVE._service(tmp_path)
    provider = HEATWAVE.HeatwaveProvider(fixture)
    service._elicitation_provider = (  # type: ignore[method-assign]
        lambda _profile_id, **_kwargs: provider
    )
    session, _attempts, preview = HEATWAVE._drive(service, fixture, stop_stage="domain")
    assert preview is not None
    return service, session, preview, before


def test_the_domain_preview_reports_the_unperformed_update(tmp_path: Path) -> None:
    service, _session, preview, before = _drive_to_domain_preview(tmp_path)
    try:
        refused = [issue for issue in preview["validation"]["errors"] if issue["code"] == CODE]
        assert refused, preview["validation"]["errors"]
        messages = [str(issue["message"]) for issue in refused]
        assert all("user-act" in message for message in messages), messages
        assert any("repost-counts" in message for message in messages), messages
        assert any("concern" in message for message in messages), messages
    finally:
        service.close()
    assert HEATWAVE.FIXTURE.read_text() == before


def test_the_domain_approval_is_refused_on_the_unperformed_update(tmp_path: Path) -> None:
    service, session, _preview, before = _drive_to_domain_preview(tmp_path)
    specification_id = str(session["specification_id"])
    try:
        version_before = service.get_specification(specification_id)["version"]
        with pytest.raises(ValueError) as refused:
            service.approve_elicitation_stage(session["session_id"], approved_by="researcher")
        text = str(refused.value)
        assert text.startswith("SPECIFICATION_INVALID"), text
        assert CODE in text, text
        after = service.get_elicitation(session["session_id"])
        assert after["stages"]["domain"]["status"] != "approved"
        assert after["status"] != "completed"
        assert service.get_specification(specification_id)["version"] == version_before
    finally:
        service.close()
    assert HEATWAVE.FIXTURE.read_text() == before


# --- criterion 9: the pinned clickbait hashes ------------------------------------------


@pytest.mark.parametrize("name", list(BINDING.PACKAGES))
def test_the_pinned_clickbait_packages_compile_with_their_hashes(tmp_path: Path, name: str) -> None:
    source = BINDING.PACKAGES[name]
    if not source.is_dir():
        pytest.skip(f"{source} is not present in this checkout")
    copy_of = tmp_path / name
    shutil.copytree(source, copy_of)
    build = StudyCompiler(copy_of).compile(tmp_path / "build")
    assert build.build_hash == BINDING.BASE_HASHES[name]
