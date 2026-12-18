"""The whole ODD methods summary, read from a run's frozen record (Issue #377).

Slice `methods-summary-odd-elements`, part two of `methods-summary-odd`; design
note T9. The entry point is `genesis.methods_summary.odd_summary(run,
build_path)`. It returns ODD's three blocks (`overview`, `design_concepts`,
`details`) holding ODD's seven elements in ODD's order, each with `element`,
`sources` and `unavailable`, and the Submodels element is exactly what
`submodels(run, build_path)` returns.

Every run record here is the one `GenesisService.get_run` returns for a run of
the build passed with it, so the manifest `odd_summary` reads is the one the run
froze. An absent source is made by deleting a file from a copy of the build or a
key from a copy of the record's `manifest`, as the Issue's working arrangement
allows. The one exception is a package module that raises on import: it cannot
be run, so its record is the one `_attach_run_manifest` builds, as
`tests/test_methods_summary_odd.py` does.

The expected values are read straight from the build's JSON files, its
`closure/` YAML and the run manifest, so each test states where a value comes
from rather than what one study happens to hold.

`genesis.methods_summary.odd_summary` does not exist on the base, so every test
imports it inside its body. No test opens a network connection or calls a
provider: model-backed processes use scripted providers or executor overrides.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import shutil
import stat
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
import yaml

from genesis.service import GenesisService
from tests.test_methods_summary_odd import (
    ENDPOINT_SENTINEL,
    KEY_VARIABLE_SENTINEL,
    OUTSIDE_COMPUTATIONAL,
    PACKAGE_STUDY,
    PROMPT_SENTINEL,
    RAISING_RULES,
    SUPPLY,
    _code_process,
    _compile,
    _completed,
    _core,
    _entry,
    _marked,
    _package,
)

PURPOSE = "Purpose"
ENTITIES = "Entities, state variables, and scales"
OVERVIEW = "Process overview and scheduling"
DESIGN = "Design concepts"
INITIALIZATION = "Initialization"
INPUT = "Input data"
SUBMODELS = "Submodels"

BLOCKS = {
    "overview": [PURPOSE, ENTITIES, OVERVIEW],
    "design_concepts": [DESIGN],
    "details": [INITIALIZATION, INPUT, SUBMODELS],
}
ALL_ELEMENTS = [name for names in BLOCKS.values() for name in names]

# The sources each element reads, from criterion 11's table. Design concepts may
# also name the two records it reads through the Submodels entries.
ELEMENT_SOURCES = {
    PURPOSE: {"closure/study.yaml"},
    ENTITIES: {
        "closure/domain.yaml",
        "state_model.json",
        "artifact_catalog.json",
        "protocol.json",
        "run.manifest.realisation.max_events",
    },
    OVERVIEW: {"processes.json", "process_graph.json"},
    DESIGN: {
        "closure/theory.yaml",
        "theory_execution_plan.json",
        "protocol.json",
        "processes.json",
        "run.manifest.condition_id",
        "run.manifest.condition.factors",
        "run.manifest.replication",
        "run.manifest.seed_scheme",
        "run.manifest.seeds",
    },
    INITIALIZATION: {
        "initialization.json",
        "state_model.json",
        "run.manifest.realisation.initialization",
    },
    INPUT: {"data_manifest.json"},
}
DESIGN_THROUGH_SUBMODELS = {"closure/code/declarations.yaml", "run.manifest.code_labels"}

CLICKBAIT = Path(__file__).parent / "golden_studies" / "clickbait_mini"
GOLDEN = Path(__file__).parent / "golden_studies"
CLICKBAIT_CAP = 5000
CLICKBAIT_CONDITION = {
    "id": "governance-disclosed-peer-visibility-high",
    "factors": {"governance": "disclosed", "peer-visibility": "high"},
}


# --- helpers ------------------------------------------------------------------


def _forget_package_modules(before: set[str]) -> None:
    for name in set(sys.modules) - before:
        if name.startswith(("genesis_package_", "genesis_outside_")) or name == "rules":
            sys.modules.pop(name, None)


@pytest.fixture(autouse=True)
def _forget_loaded_package_modules() -> Iterator[None]:
    before = set(sys.modules)
    yield
    _forget_package_modules(before)


def _summary(run: dict[str, Any], build_path: Path | None) -> dict[str, Any]:
    from genesis.methods_summary import odd_summary

    return dict(odd_summary(run, build_path))


def _submodels(run: dict[str, Any], build_path: Path | None) -> dict[str, Any]:
    from genesis.methods_summary import submodels

    return dict(submodels(run, build_path))


def _elements(result: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """The seven elements by name, after checking criteria 1 to 3 hold."""
    _check_structure(result)
    return {
        element["element"]: element
        for block in ("overview", "design_concepts", "details")
        for element in result[block]
    }


def _check_structure(result: dict[str, Any]) -> None:
    assert set(result) == {"protocol", "overview", "design_concepts", "details"}
    assert result["protocol"] == "ODD"
    for block, names in BLOCKS.items():
        assert isinstance(result[block], list), block
        assert [element.get("element") for element in result[block]] == names, block
        for element in result[block]:
            assert {"element", "sources", "unavailable"} <= set(element), element["element"]
            for key in ("sources", "unavailable"):
                listed = element[key]
                assert isinstance(listed, list), (element["element"], key)
                assert all(isinstance(name, str) for name in listed), (element["element"], key)
                assert listed == sorted(listed), (element["element"], key)
            assert not set(element["sources"]) & set(element["unavailable"]), element["element"]


def _json(build: Path, name: str) -> Any:
    return json.loads((build / name).read_text())


def _yaml(build: Path, name: str) -> Any:
    return yaml.safe_load((build / name).read_bytes())


def _copy_build(build: Path, target: Path) -> Path:
    shutil.copytree(build, target)
    for root, dirs, files in os.walk(target):
        for name in dirs + files:
            path = Path(root) / name
            path.chmod(path.stat().st_mode | stat.S_IWUSR)
    target.chmod(target.stat().st_mode | stat.S_IWUSR)
    return target


def _without_manifest_key(run: dict[str, Any], dotted: str) -> dict[str, Any]:
    """A copy of ``run`` whose manifest lacks the key at ``dotted``."""
    changed = copy.deepcopy(run)
    *parents, last = dotted.split(".")
    holder = changed["manifest"]
    for part in parents:
        holder = holder[part]
    assert last in holder, dotted
    del holder[last]
    return changed


def _leaves(value: Any) -> Iterator[Any]:
    if isinstance(value, dict):
        for key, item in value.items():
            yield key
            yield from _leaves(item)
    elif isinstance(value, list):
        for item in value:
            yield from _leaves(item)
    else:
        yield value


def _strings(value: Any) -> list[str]:
    return [leaf for leaf in _leaves(value) if isinstance(leaf, str)]


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


# --- real runs ------------------------------------------------------------------


def _clickbait_run(root: Path) -> tuple[Path, dict[str, Any], Path]:
    """A capped clickbait_mini run compiled from an editable copy of the package."""
    from tests.test_clickbait_end_to_end import _overrides

    workspace = root / "workspace"
    source = workspace / "studies" / "clickbait-mini"
    source.parent.mkdir(parents=True)
    shutil.copytree(CLICKBAIT, source)
    service = GenesisService(workspace)
    try:
        build = service.compile_study("studies/clickbait-mini", "builds/clickbait-mini")["path"]
        service.create_run(
            {
                "id": "clickbait-run",
                "study_id": "clickbait-mini",
                "build": build,
                "condition_id": CLICKBAIT_CONDITION["id"],
                "condition": copy.deepcopy(CLICKBAIT_CONDITION),
                "replication": 1,
                "max_events": CLICKBAIT_CAP,
            }
        )
        assert service.execute_run("clickbait-run", executor_overrides=_overrides())["status"] == (
            "completed"
        )
        run = service.get_run("clickbait-run")
    finally:
        service.close()
    assert run["manifest"]["realisation"]["max_events"] == CLICKBAIT_CAP
    return Path(build), run, source


def _platform_run(root: Path) -> tuple[Path, dict[str, Any]]:
    """A platform_governance run that names its own empirical initialization."""
    from tests.test_release_qualification import _workspace_for

    service = _workspace_for(root, "platform_governance")
    try:
        build = Path(service.get_run("platform-governance-run")["build"])
        initialization = _json(build, "initialization.json")
        service.create_run(
            {
                "id": "platform-world",
                "study_id": "platform-governance",
                "build": str(build),
                "initialization": {
                    "id": "population",
                    "data_source": initialization["data_source"],
                },
            }
        )
        assert service.execute_run("platform-world")["status"] == "completed"
        run = service.get_run("platform-world")
    finally:
        service.close()
    assert run["manifest"]["realisation"]["initialization"]
    return build, run


def _package_run(service: GenesisService) -> tuple[Path, dict[str, Any]]:
    """Declared, outside and caller-supplied code, two stochastic processes and a lag.

    `draw` is stochastic with no stream named, `dice` names the stream `dice`,
    `score` is declared package code that draws nothing, and the theory binds a
    one-round precedence from `score` to `draw`.
    """
    dice = _code_process("dice", "package:rules:draw", mode="stochastic")
    dice["executor"]["parameters"]["random_stream"] = "dice"
    source = _package(
        service.workspace,
        [
            _code_process("score", "package:rules:score"),
            _code_process("draw", "package:rules:draw", mode="stochastic"),
            dice,
            _code_process("outside", OUTSIDE_COMPUTATIONAL),
            _marked(),
        ],
        [_entry("score"), _entry("draw", draws_random=True)],
    )
    protocol = yaml.safe_load((source / "protocol.yaml").read_text())
    protocol["random_streams"] = [{"id": "dice", "seed": 7}, {"id": "conventional", "seed": 3}]
    (source / "protocol.yaml").write_text(yaml.safe_dump(protocol, sort_keys=False))
    theory = yaml.safe_load((source / "theory.yaml").read_text())
    theory["constructs"] = [
        {"id": "scoring", "theory_role": "assessment"},
        {"id": "chance", "theory_role": "variation"},
    ]
    theory["relations"] = [
        {
            "id": "score-before-draw",
            "from": "scoring",
            "to": "chance",
            "relation": "a score informs the next round's draw",
            "execution": {
                "kind": "precedence",
                "producer_process": "score",
                "consumer_process": "draw",
                "lag_rounds": 1,
            },
        }
    ]
    (source / "theory.yaml").write_text(yaml.safe_dump(theory, sort_keys=False))
    build = _compile(service, source)
    run = _completed(service, build, overrides=SUPPLY)
    assert run["manifest"]["code_labels"]["draw"]["opaque"] is False
    return build, run


@pytest.fixture(scope="module")
def clickbait(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, dict[str, Any]]:
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("GENESIS_INTENT_CHECK", "0")
        build, run, _source = _clickbait_run(tmp_path_factory.mktemp("clickbait"))
    return build, run


@pytest.fixture(scope="module")
def platform(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, dict[str, Any]]:
    from tests.test_release_qualification import GoldenProvider

    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("GENESIS_INTENT_CHECK", "0")
        patch.setattr("genesis.service.OpenAICompatibleProvider", GoldenProvider)
        return _platform_run(tmp_path_factory.mktemp("platform").resolve())


@pytest.fixture(scope="module")
def package(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, dict[str, Any]]:
    before = set(sys.modules)
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("GENESIS_INTENT_CHECK", "0")
        workspace = tmp_path_factory.mktemp("package") / "ws"
        workspace.mkdir()
        service = GenesisService(workspace)
        try:
            result = _package_run(service)
        finally:
            service.close()
    _forget_package_modules(before)
    return result


@pytest.fixture
def service(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[GenesisService]:
    monkeypatch.setenv("GENESIS_INTENT_CHECK", "0")
    workspace = tmp_path / "ws"
    workspace.mkdir()
    opened = GenesisService(workspace)
    try:
        yield opened
    finally:
        opened.close()


# --- Criteria 1 to 4: the structure ----------------------------------------------


def test_the_summary_has_exactly_its_four_keys_and_says_it_is_odd(
    clickbait: tuple[Path, dict[str, Any]],
) -> None:
    build, run = clickbait

    result = _summary(run, build)

    assert set(result) == {"protocol", "overview", "design_concepts", "details"}
    assert result["protocol"] == "ODD"


def test_the_three_blocks_hold_the_seven_odd_elements_in_odd_order(
    clickbait: tuple[Path, dict[str, Any]],
) -> None:
    build, run = clickbait

    result = _summary(run, build)

    assert [element["element"] for element in result["overview"]] == [
        "Purpose",
        "Entities, state variables, and scales",
        "Process overview and scheduling",
    ]
    assert [element["element"] for element in result["design_concepts"]] == ["Design concepts"]
    assert [element["element"] for element in result["details"]] == [
        "Initialization",
        "Input data",
        "Submodels",
    ]


@pytest.mark.parametrize("fixture", ["clickbait", "platform", "package"])
def test_every_element_lists_sorted_disjoint_sources_and_unavailable(
    fixture: str, request: pytest.FixtureRequest
) -> None:
    build, run = request.getfixturevalue(fixture)

    elements = _elements(_summary(run, build))

    assert list(elements) == ALL_ELEMENTS
    for name in ALL_ELEMENTS:
        if name == SUBMODELS:
            continue
        listed = set(elements[name]["sources"]) | set(elements[name]["unavailable"])
        assert ELEMENT_SOURCES[name] <= listed, name
        allowed = ELEMENT_SOURCES[name] | (DESIGN_THROUGH_SUBMODELS if name == DESIGN else set())
        assert listed <= allowed, (name, sorted(listed - allowed))


def test_an_intact_run_reads_every_source_it_names(
    clickbait: tuple[Path, dict[str, Any]],
) -> None:
    """A present source recorded as null, such as the run's own initialization, is read."""
    build, run = clickbait
    assert run["manifest"]["realisation"]["initialization"] is None

    elements = _elements(_summary(run, build))

    for name, expected in ELEMENT_SOURCES.items():
        assert expected <= set(elements[name]["sources"]), name
        assert not expected & set(elements[name]["unavailable"]), name
    assert elements[INITIALIZATION]["run_initialization"] is None


@pytest.mark.parametrize("fixture", ["clickbait", "platform", "package"])
def test_the_submodels_element_is_what_submodels_returns(
    fixture: str, request: pytest.FixtureRequest
) -> None:
    build, run = request.getfixturevalue(fixture)

    elements = _elements(_summary(run, build))

    assert elements[SUBMODELS] == _submodels(run, build)
    assert _summary(run, build)["details"][2] == _submodels(run, build)


# --- Criterion 5: Purpose --------------------------------------------------------


@pytest.mark.parametrize("fixture", ["clickbait", "platform"])
def test_purpose_is_the_study_s_own_statement_in_the_closure(
    fixture: str, request: pytest.FixtureRequest
) -> None:
    build, run = request.getfixturevalue(fixture)
    study = _yaml(build, "closure/study.yaml")

    purpose = _elements(_summary(run, build))[PURPOSE]

    for field in ("study_id", "title", "description", "source_citations"):
        assert purpose[field] == study.get(field), field
    assert purpose["sources"] == ["closure/study.yaml"]
    assert purpose["unavailable"] == []


def test_platform_purpose_carries_its_source_citations(
    platform: tuple[Path, dict[str, Any]],
) -> None:
    build, run = platform

    purpose = _elements(_summary(run, build))[PURPOSE]

    assert purpose["source_citations"] == ["doi:10.1000/platform-governance"]
    assert purpose["study_id"] == "platform-governance"


# --- Criterion 6: Entities, state variables, and scales -------------------------


@pytest.mark.parametrize("fixture", ["clickbait", "platform", "package"])
def test_entities_are_the_recorded_actors_states_artifacts_and_scales(
    fixture: str, request: pytest.FixtureRequest
) -> None:
    build, run = request.getfixturevalue(fixture)
    domain = _yaml(build, "closure/domain.yaml")
    protocol = _json(build, "protocol.json")

    entities = _elements(_summary(run, build))[ENTITIES]

    assert entities["actors"] == [
        {
            "id": actor.get("id"),
            "theory_role": actor.get("theory_role"),
            "description": actor.get("description"),
        }
        for actor in (domain.get("actors") or [])
    ]
    assert entities["state_variables"] == [
        {
            "id": state.get("id"),
            "value_type": state.get("value_type"),
            "persistence": state.get("persistence"),
        }
        for state in _json(build, "state_model.json")
    ]
    assert entities["artifacts"] == [
        {
            "id": artifact.get("id"),
            "artifact_type": artifact.get("artifact_type"),
            "visibility": artifact.get("visibility"),
            "lifecycle_scope": artifact.get("lifecycle_scope"),
        }
        for artifact in _json(build, "artifact_catalog.json")
    ]
    assert entities["scales"] == {
        "time_model": protocol.get("time_model"),
        "termination": protocol.get("termination"),
        "max_events": run["manifest"]["realisation"].get("max_events"),
    }


def test_entities_name_the_platform_actors_including_one_with_no_role(
    platform: tuple[Path, dict[str, Any]],
) -> None:
    build, run = platform

    entities = _elements(_summary(run, build))[ENTITIES]

    assert {"id": "user", "theory_role": None, "description": None} in entities["actors"]
    assert entities["actors"][0]["id"] == "creator"
    assert entities["actors"][0]["theory_role"] == "variation-producer"


def test_the_run_s_own_event_cap_is_its_scale(clickbait: tuple[Path, dict[str, Any]]) -> None:
    build, run = clickbait

    entities = _elements(_summary(run, build))[ENTITIES]

    assert entities["scales"]["max_events"] == CLICKBAIT_CAP
    assert entities["scales"]["time_model"]["end"] == 6


# --- Criterion 7: Process overview and scheduling --------------------------------


@pytest.mark.parametrize("fixture", ["clickbait", "platform", "package"])
def test_the_process_overview_follows_processes_json_and_the_process_graph(
    fixture: str, request: pytest.FixtureRequest
) -> None:
    build, run = request.getfixturevalue(fixture)
    processes = _json(build, "processes.json")
    graph = _json(build, "process_graph.json")
    modes = {entry["process_id"]: entry["mode"] for entry in _submodels(run, build)["processes"]}

    overview = _elements(_summary(run, build))[OVERVIEW]

    assert [entry["process_id"] for entry in overview["processes"]] == [
        process["id"] for process in processes
    ]
    for entry, process in zip(overview["processes"], processes, strict=True):
        assert set(entry) == {
            "process_id",
            "mode",
            "trigger",
            "theory_function",
            "dependencies",
        }, entry
        assert entry["mode"] == modes[process["id"]], process["id"]
        assert entry["trigger"] == process.get("trigger"), process["id"]
        assert entry["theory_function"] == process.get("theory_function"), process["id"]
        assert entry["dependencies"] == [
            {"dependency": edge["dependency"], "delayed": edge["delayed"], "delay": edge["delay"]}
            for edge in graph[process["id"]]
        ], process["id"]


def test_a_lagged_theory_edge_shows_delayed_and_its_delay(
    package: tuple[Path, dict[str, Any]],
) -> None:
    build, run = package

    overview = _elements(_summary(run, build))[OVERVIEW]

    entries = {entry["process_id"]: entry for entry in overview["processes"]}
    assert entries["draw"]["dependencies"] == [
        {"dependency": "score", "delayed": True, "delay": {"rounds": 1}}
    ]
    assert entries["score"]["dependencies"] == []
    assert entries["draw"]["mode"] == "stochastic"
    assert entries["marked"]["mode"] == "deterministic"


def test_clickbait_triggers_and_theory_functions_are_as_recorded(
    clickbait: tuple[Path, dict[str, Any]],
) -> None:
    build, run = clickbait

    overview = _elements(_summary(run, build))[OVERVIEW]

    entries = {entry["process_id"]: entry for entry in overview["processes"]}
    assert entries["select-title"]["theory_function"] == "selective attention"
    assert entries["write-article"]["dependencies"] == [
        {"dependency": "form-strategy", "delayed": False, "delay": None}
    ]
    assert entries["form-strategy"]["trigger"] == _json(build, "processes.json")[0]["trigger"]


# --- Criterion 8: Design concepts ------------------------------------------------


@pytest.mark.parametrize("fixture", ["clickbait", "platform", "package"])
def test_design_concepts_are_read_from_theory_protocol_and_the_run(
    fixture: str, request: pytest.FixtureRequest
) -> None:
    build, run = request.getfixturevalue(fixture)
    theory = _yaml(build, "closure/theory.yaml")
    plan = _json(build, "theory_execution_plan.json")
    protocol = _json(build, "protocol.json")
    processes = _json(build, "processes.json")
    manifest = run["manifest"]

    design = _elements(_summary(run, build))[DESIGN]

    assert design["theory"]["theory_family"] == theory.get("theory_family")
    assert design["theory"]["constructs"] == (theory.get("constructs") or [])
    assert design["theory"]["theory_functions"] == [
        {"process_id": process["id"], "theory_function": process.get("theory_function")}
        for process in processes
    ]
    for key in ("mechanism_bindings", "feedback_bindings", "precedence_edges", "annotations"):
        assert design["theory"][key] == plan[key], key
    assert design["factors"] == protocol["factors"]
    assert design["conditions"] == protocol["conditions"]
    run_condition = design["run_condition"]
    assert len(run_condition) == 3, run_condition
    assert run_condition["condition_id"] == manifest["condition_id"]
    assert run_condition["replication"] == manifest["replication"]
    # A run created with no condition records `condition: {}`, so its factors are `{}`.
    assert manifest["condition"].get("factors", {}) in list(run_condition.values())
    stochasticity = design["stochasticity"]
    assert stochasticity["random_streams"] == protocol["random_streams"]
    assert stochasticity["matching"] == protocol["matching"]
    assert stochasticity["seed_scheme"] == manifest["seed_scheme"]
    assert stochasticity["seeds"] == manifest["seeds"]


def test_clickbait_design_concepts_carry_its_factors_streams_and_condition(
    clickbait: tuple[Path, dict[str, Any]],
) -> None:
    build, run = clickbait

    design = _elements(_summary(run, build))[DESIGN]

    assert [factor["id"] for factor in design["factors"]] == ["governance", "peer-visibility"]
    assert design["run_condition"]["condition_id"] == CLICKBAIT_CONDITION["id"]
    assert CLICKBAIT_CONDITION["factors"] in list(design["run_condition"].values())
    assert design["stochasticity"]["matching"]["enabled"] is True
    assert [s["id"] for s in design["stochasticity"]["random_streams"]] == [
        "initial-world",
        "conventional",
    ]
    assert design["theory"]["theory_family"] == "platform-governance-social-influence"
    assert design["stochasticity"]["processes"] == [
        {"process_id": "select-title", "stream": "conventional"}
    ]


def test_only_processes_that_draw_random_values_are_listed_with_their_stream(
    package: tuple[Path, dict[str, Any]],
) -> None:
    """`draw` names no stream, so its stream is the runtime's "conventional"."""
    build, run = package

    design = _elements(_summary(run, build))[DESIGN]

    listed = sorted(design["stochasticity"]["processes"], key=lambda entry: entry["process_id"])
    assert listed == [
        {"process_id": "dice", "stream": "dice"},
        {"process_id": "draw", "stream": "conventional"},
    ]
    assert design["theory"]["precedence_edges"] == [
        {"consumer": "draw", "lag_rounds": 1, "producer": "score"}
    ]
    assert [c["id"] for c in design["theory"]["constructs"]] == ["scoring", "chance"]


def test_design_concepts_name_the_declarations_and_labels_as_submodels_does(
    package: tuple[Path, dict[str, Any]],
) -> None:
    build, run = package
    elements = _elements(_summary(run, build))
    design, submodels = elements[DESIGN], elements[SUBMODELS]

    for name in sorted(DESIGN_THROUGH_SUBMODELS):
        assert (name in design["sources"]) == (name in submodels["sources"]), name
        assert (name in design["unavailable"]) == (name in submodels["unavailable"]), name
        assert name in set(design["sources"]) | set(design["unavailable"]), name


# --- Criterion 9: Initialization -------------------------------------------------


@pytest.mark.parametrize("fixture", ["clickbait", "platform", "package"])
def test_initialization_is_the_recorded_mode_states_and_run_world(
    fixture: str, request: pytest.FixtureRequest
) -> None:
    build, run = request.getfixturevalue(fixture)
    recorded = _json(build, "initialization.json")

    initialization = _elements(_summary(run, build))[INITIALIZATION]

    for field in ("mode", "data_source", "origin", "state_field"):
        assert initialization[field] == recorded.get(field), field
    assert initialization["initial_states"] == [
        {"id": state.get("id"), "initial": state.get("initial")}
        for state in _json(build, "state_model.json")
    ]
    assert initialization["run_initialization"] == (
        run["manifest"]["realisation"].get("initialization")
    )


def test_platform_initialization_is_empirical_and_names_the_run_s_world(
    platform: tuple[Path, dict[str, Any]],
) -> None:
    build, run = platform

    initialization = _elements(_summary(run, build))[INITIALIZATION]

    assert initialization["mode"] == "empirical"
    assert initialization["data_source"] == "data/population.csv"
    assert initialization["state_field"] == "population"
    assert initialization["run_initialization"] == {
        "id": "population",
        "data_source": "data/population.csv",
    }
    assert "run.manifest.realisation.initialization" in initialization["sources"]


def test_a_run_that_named_no_world_has_a_null_run_initialization(
    clickbait: tuple[Path, dict[str, Any]],
) -> None:
    build, run = clickbait

    initialization = _elements(_summary(run, build))[INITIALIZATION]

    assert initialization["run_initialization"] is None
    assert initialization["mode"] == "researcher"
    assert initialization["data_source"] is None
    assert "initialization.json" in initialization["sources"]


# --- Criterion 10: Input data ----------------------------------------------------


def test_input_data_names_the_population_asset_and_its_digest_not_its_contents(
    platform: tuple[Path, dict[str, Any]],
) -> None:
    build, run = platform
    data = (build / "data" / "population.csv").read_bytes()
    rows = [line for line in data.decode("utf-8").splitlines()[1:] if line.strip()]
    assert rows

    result = _summary(run, build)
    input_data = _elements(result)[INPUT]

    assert input_data["assets"] == _json(build, "data_manifest.json")
    assert input_data["assets"] == {"population.csv": _sha256(data)}
    assert input_data["sources"] == ["data_manifest.json"]
    for row in rows:
        assert not any(row in text for text in _strings(result)), row


def test_a_study_with_no_data_has_no_assets(clickbait: tuple[Path, dict[str, Any]]) -> None:
    build, run = clickbait

    input_data = _elements(_summary(run, build))[INPUT]

    assert input_data["assets"] == {}
    assert input_data["sources"] == ["data_manifest.json"]
    assert input_data["unavailable"] == []


# --- Criterion 11: no build, and one source removed ------------------------------


def test_with_no_build_every_element_names_its_build_files_unavailable(
    clickbait: tuple[Path, dict[str, Any]],
) -> None:
    _build, run = clickbait
    manifest = run["manifest"]

    elements = _elements(_summary(run, None))

    build_files = {
        name: {source for source in sources if not source.startswith("run.manifest.")}
        for name, sources in ELEMENT_SOURCES.items()
    }
    for name, files in build_files.items():
        assert files <= set(elements[name]["unavailable"]), name
        assert not files & set(elements[name]["sources"]), name
    assert elements[SUBMODELS] == _submodels(run, None)

    purpose = elements[PURPOSE]
    assert [purpose[f] for f in ("study_id", "title", "description", "source_citations")] == [
        None
    ] * 4
    entities = elements[ENTITIES]
    assert (entities["actors"], entities["state_variables"], entities["artifacts"]) == ([], [], [])
    assert entities["scales"] == {
        "time_model": None,
        "termination": None,
        "max_events": CLICKBAIT_CAP,
    }
    assert elements[OVERVIEW]["processes"] == []
    design = elements[DESIGN]
    assert design["theory"] == {
        "theory_family": None,
        "constructs": [],
        "theory_functions": [],
        "mechanism_bindings": [],
        "feedback_bindings": [],
        "precedence_edges": [],
        "annotations": [],
    }
    assert (design["factors"], design["conditions"]) == ([], [])
    assert design["run_condition"]["condition_id"] == manifest["condition_id"]
    stochasticity = design["stochasticity"]
    assert (stochasticity["random_streams"], stochasticity["matching"]) == ([], {})
    assert stochasticity["processes"] == []
    assert stochasticity["seeds"] == manifest["seeds"]
    assert stochasticity["seed_scheme"] == manifest["seed_scheme"]
    initialization = elements[INITIALIZATION]
    for field in ("mode", "data_source", "origin", "state_field"):
        assert initialization[field] is None, field
    assert initialization["initial_states"] == []
    assert elements[INPUT]["assets"] == {}


# Which fields of which element each source feeds, and the value they take when
# it cannot be read. A path with `*` applies to each item of a list; a field
# under `run_condition` is found by the value the intact run gives it.
_MISSING_DATA: dict[str, dict[str, dict[str, Any]]] = {
    "closure/study.yaml": {
        PURPOSE: {
            "study_id": None,
            "title": None,
            "description": None,
            "source_citations": None,
        }
    },
    "closure/domain.yaml": {ENTITIES: {"actors": []}},
    "artifact_catalog.json": {ENTITIES: {"artifacts": []}},
    "run.manifest.realisation.max_events": {ENTITIES: {"scales.max_events": None}},
    "state_model.json": {
        ENTITIES: {"state_variables": []},
        INITIALIZATION: {"initial_states": []},
    },
    "protocol.json": {
        ENTITIES: {"scales.time_model": None, "scales.termination": None},
        DESIGN: {
            "factors": [],
            "conditions": [],
            "stochasticity.random_streams": [],
            "stochasticity.matching": {},
        },
    },
    "processes.json": {
        OVERVIEW: {"processes": []},
        DESIGN: {"theory.theory_functions": [], "stochasticity.processes": []},
        SUBMODELS: {},
    },
    "process_graph.json": {OVERVIEW: {"processes.*.dependencies": "[] or null"}},
    "closure/theory.yaml": {DESIGN: {"theory.theory_family": None, "theory.constructs": []}},
    "theory_execution_plan.json": {
        DESIGN: {
            "theory.mechanism_bindings": [],
            "theory.feedback_bindings": [],
            "theory.precedence_edges": [],
            "theory.annotations": [],
        }
    },
    "run.manifest.condition_id": {DESIGN: {"run_condition.<condition_id>": None}},
    "run.manifest.condition.factors": {DESIGN: {"run_condition.<condition.factors>": {}}},
    "run.manifest.replication": {DESIGN: {"run_condition.<replication>": None}},
    "run.manifest.seed_scheme": {DESIGN: {"stochasticity.seed_scheme": None}},
    "run.manifest.seeds": {DESIGN: {"stochasticity.seeds": {}}},
    "closure/code/declarations.yaml": {
        SUBMODELS: {},
        DESIGN: {"stochasticity.processes": "not asserted"},
    },
    "run.manifest.code_labels": {
        SUBMODELS: {},
        DESIGN: {"stochasticity.processes": "not asserted"},
    },
    "run.manifest.executor_code": {SUBMODELS: {}},
    "run.manifest.model_versions": {SUBMODELS: {}},
    "prompt_templates.json": {SUBMODELS: {}},
    "initialization.json": {
        INITIALIZATION: {"mode": None, "data_source": None, "origin": None, "state_field": None}
    },
    "run.manifest.realisation.initialization": {INITIALIZATION: {"run_initialization": None}},
    "data_manifest.json": {INPUT: {"assets": {}}},
}

# The run each removal is made from: one that holds the source, and in which a
# removal changes something a test can see.
_REMOVALS = [
    ("closure/study.yaml", "clickbait"),
    ("closure/domain.yaml", "platform"),
    ("artifact_catalog.json", "clickbait"),
    ("run.manifest.realisation.max_events", "clickbait"),
    ("state_model.json", "clickbait"),
    ("protocol.json", "clickbait"),
    ("processes.json", "clickbait"),
    ("processes.json", "package"),
    ("process_graph.json", "package"),
    ("closure/theory.yaml", "package"),
    ("theory_execution_plan.json", "package"),
    ("run.manifest.condition_id", "clickbait"),
    ("run.manifest.condition.factors", "clickbait"),
    ("run.manifest.replication", "clickbait"),
    ("run.manifest.seed_scheme", "clickbait"),
    ("run.manifest.seeds", "clickbait"),
    ("closure/code/declarations.yaml", "package"),
    ("run.manifest.code_labels", "package"),
    ("run.manifest.executor_code", "package"),
    ("run.manifest.model_versions", "clickbait"),
    ("prompt_templates.json", "clickbait"),
    ("initialization.json", "platform"),
    ("run.manifest.realisation.initialization", "platform"),
    ("data_manifest.json", "platform"),
]

_MANIFEST_ORIGINAL = {
    "run.manifest.condition_id": lambda manifest: manifest["condition_id"],
    "run.manifest.condition.factors": lambda manifest: manifest["condition"]["factors"],
    "run.manifest.replication": lambda manifest: manifest["replication"],
}


def _resolve(path: str, intact: dict[str, Any], manifest: dict[str, Any], source: str) -> str:
    """A `run_condition.<…>` path made concrete by the key the intact value sits under."""
    if not path.startswith("run_condition.<"):
        return path
    original = _MANIFEST_ORIGINAL[source](manifest)
    keys = [key for key, value in intact["run_condition"].items() if value == original]
    assert len(keys) == 1, (source, intact["run_condition"])
    return f"run_condition.{keys[0]}"


def _get(element: dict[str, Any], path: str) -> Any:
    value: Any = element
    for part in path.split("."):
        value = value[part]
    return value


def _strip(element: dict[str, Any], paths: list[str]) -> dict[str, Any]:
    """The element without `sources`, `unavailable` and the fields at ``paths``."""
    stripped = copy.deepcopy(element)
    stripped.pop("sources", None)
    stripped.pop("unavailable", None)
    for path in paths:
        if ".*." in path:
            head, tail = path.split(".*.")
            for item in _get(stripped, head):
                item.pop(tail, None)
            continue
        *parents, last = path.split(".")
        holder: Any = stripped
        for part in parents:
            holder = holder[part]
        holder.pop(last, None)
    return stripped


def _remove(
    source: str, build: Path, run: dict[str, Any], tmp_path: Path
) -> tuple[Path, dict[str, Any]]:
    if source.startswith("run.manifest."):
        return build, _without_manifest_key(run, source.removeprefix("run.manifest."))
    copied = _copy_build(build, tmp_path / "copied-build")
    target = copied / source
    assert target.is_file(), source
    target.unlink()
    return copied, run


@pytest.mark.parametrize(("source", "fixture"), _REMOVALS, ids=[f"{s}@{f}" for s, f in _REMOVALS])
def test_removing_one_source_changes_only_what_it_feeds(
    source: str, fixture: str, request: pytest.FixtureRequest, tmp_path: Path
) -> None:
    build, run = request.getfixturevalue(fixture)
    intact = _elements(_summary(run, build))
    for name in _MISSING_DATA[source]:
        assert source in intact[name]["sources"], (name, intact[name]["sources"])

    changed_build, changed_run = _remove(source, build, run, tmp_path)
    changed = _elements(_summary(changed_run, changed_build))

    dependents = _MISSING_DATA[source]
    assert changed[SUBMODELS] == _submodels(changed_run, changed_build)
    for name in ALL_ELEMENTS:
        if name not in dependents:
            assert changed[name] == intact[name], name
            continue
        assert source in changed[name]["unavailable"], (name, changed[name]["unavailable"])
        assert source not in changed[name]["sources"], name
        if name == SUBMODELS:
            continue
        fed = {
            _resolve(path, intact[name], run["manifest"], source): missing
            for path, missing in dependents[name].items()
        }
        for path, missing in fed.items():
            if missing == "not asserted":
                continue
            if missing == "[] or null":
                head, tail = path.split(".*.")
                for item in _get(changed[name], head):
                    assert item[tail] in ([], None), (name, path, item)
                continue
            assert _get(changed[name], path) == missing, (name, path)
        assert _strip(changed[name], list(fed)) == _strip(intact[name], list(fed)), name


def test_removing_processes_json_empties_the_process_lists_and_spares_four_elements(
    clickbait: tuple[Path, dict[str, Any]], tmp_path: Path
) -> None:
    build, run = clickbait
    intact = _elements(_summary(run, build))
    copied = _copy_build(build, tmp_path / "copied-build")
    (copied / "processes.json").unlink()

    changed = _elements(_summary(run, copied))

    assert changed[OVERVIEW]["processes"] == []
    assert changed[SUBMODELS]["processes"] == []
    assert changed[DESIGN]["theory"]["theory_functions"] == []
    assert changed[DESIGN]["stochasticity"]["processes"] == []
    for name in (OVERVIEW, DESIGN, SUBMODELS):
        assert "processes.json" in changed[name]["unavailable"], name
    for name in (PURPOSE, ENTITIES, INITIALIZATION, INPUT):
        assert changed[name] == intact[name], name


def test_removing_the_shared_state_model_empties_both_state_lists_only(
    clickbait: tuple[Path, dict[str, Any]], tmp_path: Path
) -> None:
    build, run = clickbait
    intact = _elements(_summary(run, build))
    copied = _copy_build(build, tmp_path / "copied-build")
    (copied / "state_model.json").unlink()

    changed = _elements(_summary(run, copied))

    assert intact[ENTITIES]["state_variables"]
    assert intact[INITIALIZATION]["initial_states"]
    assert changed[ENTITIES]["state_variables"] == []
    assert changed[INITIALIZATION]["initial_states"] == []
    for name, field in ((ENTITIES, "state_variables"), (INITIALIZATION, "initial_states")):
        assert "state_model.json" in changed[name]["unavailable"], name
        assert _strip(changed[name], [field]) == _strip(intact[name], [field]), name
    for name in (PURPOSE, OVERVIEW, DESIGN, INPUT, SUBMODELS):
        assert changed[name] == intact[name], name


# --- Criterion 12: the frozen record, not the editable package -----------------


def test_editing_or_removing_the_editable_package_changes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GENESIS_INTENT_CHECK", "0")
    build, run, source = _clickbait_run(tmp_path)
    before = _summary(run, build)

    for name, changes in (
        ("study.yaml", {"title": "EDITED TITLE", "description": "EDITED", "source_citations": []}),
        ("domain.yaml", {"actors": [{"id": "edited-actor", "theory_role": "edited"}]}),
        ("theory.yaml", {"theory_family": "edited-family", "constructs": []}),
        ("protocol.yaml", {"factors": [{"id": "edited", "levels": ["a", "b"]}]}),
    ):
        document = yaml.safe_load((source / name).read_text())
        document.update(changes)
        (source / name).write_text(yaml.safe_dump(document, sort_keys=False))
    edited = _summary(run, build)
    shutil.rmtree(source)
    removed = _summary(run, build)

    assert edited == before
    assert removed == before
    assert "EDITED" not in json.dumps(edited)


# --- Criterion 13: nothing is imported -------------------------------------------


def test_a_package_module_that_raises_on_import_is_never_imported(
    service: GenesisService,
) -> None:
    source = _package(
        service.workspace,
        [_code_process("score", "package:rules:score")],
        [_entry("score")],
        rules=RAISING_RULES,
    )
    build = _compile(service, source)
    service.create_run({"id": "r", "study_id": PACKAGE_STUDY, "build": str(build)})
    run = service._attach_run_manifest(service.get_run("r"))
    modules_before = set(sys.modules)

    elements = _elements(_summary(run, build))

    assert list(elements) == ALL_ELEMENTS
    assert elements[PURPOSE]["study_id"] == PACKAGE_STUDY
    assert [entry["process_id"] for entry in elements[OVERVIEW]["processes"]] == ["score"]
    added = set(sys.modules) - modules_before
    assert not any(
        name.startswith(("genesis_package_", "genesis_outside_")) or name == "rules"
        for name in added
    ), added


# --- Criterion 14: no model text, endpoint or key --------------------------------


def test_no_prompt_text_endpoint_or_key_variable_is_returned(
    service: GenesisService, monkeypatch: pytest.MonkeyPatch
) -> None:
    build, run = _core(service, monkeypatch)
    assert (build / "model_profiles.json").is_file()

    result = _summary(run, build)

    for text in _strings(result):
        for sentinel in (PROMPT_SENTINEL, ENDPOINT_SENTINEL, KEY_VARIABLE_SENTINEL):
            assert sentinel not in text, (sentinel, text)
    for element in _elements(result).values():
        assert "model_profiles.json" not in element["sources"], element["element"]


@pytest.mark.parametrize("fixture", ["clickbait", "platform", "package"])
def test_model_profiles_are_never_a_source(fixture: str, request: pytest.FixtureRequest) -> None:
    build, run = request.getfixturevalue(fixture)

    elements = _elements(_summary(run, build))

    for element in elements.values():
        assert "model_profiles.json" not in element["sources"], element["element"]
        assert "model_profiles.json" not in element["unavailable"], element["element"]


# --- Criterion 15: plain, repeatable data ---------------------------------------


@pytest.mark.parametrize("fixture", ["clickbait", "platform", "package"])
def test_two_calls_give_equal_json_serialisable_results(
    fixture: str, request: pytest.FixtureRequest
) -> None:
    build, run = request.getfixturevalue(fixture)
    run_before = copy.deepcopy(run)

    first = _summary(run, build)
    second = _summary(run, build)
    unbuilt = _summary(run, None)

    assert first == second
    assert unbuilt == _summary(run, None)
    json.dumps(first, sort_keys=True)
    json.dumps(unbuilt, sort_keys=True)
    assert json.loads(json.dumps(first, sort_keys=True)) == first
    assert run == run_before
