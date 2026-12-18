"""The ODD Submodels element, read from a run's frozen record (Issue #375).

Slice `methods-summary-odd`, part one; design note T8 and T9. The entry point
is `genesis.methods_summary.submodels(run, build_path)`. It returns one entry
for every process of the build's `processes.json`, each marked with exactly one
of "core executor", "declared package code" or "opaque code", annotated as
"outside code", "supplied by the caller", "extension" or "unknown", and carrying
its declaration when it is declared package code. Every mark, annotation and
declaration is read from the run record passed in and the build directory,
never from the editable package and never by importing code.

Each run record here is the one `GenesisService.get_run` returns for a run of
the build passed with it, so the manifest `submodels` reads is the one the run
froze. A run frozen before a record existed is made by removing that key from a
real record's `manifest`, as the Issue's working arrangement allows. The one
exception is a package module that raises on import: it cannot be run, so its
record is the one `_attach_run_manifest` builds, as
`tests/test_declaration_digest_and_opaque_label.py` does.

`genesis.methods_summary` does not exist on the base, so every test imports it
inside its body. No test opens a network connection or calls a provider: the
model-backed processes use a scripted provider.
"""

from __future__ import annotations

import copy
import hashlib
import json
import shutil
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
import yaml

from genesis.providers import ProviderResponse
from genesis.replay import ReplayMode
from genesis.service import GenesisService
from tests.test_used_extensions_pinned import ALPHA, _register

CORE = "core executor"
DECLARED = "declared package code"
OPAQUE = "opaque code"
LAYERS = {CORE, DECLARED, OPAQUE}

OUTSIDE = "outside code"
CALLER = "supplied by the caller"
EXTENSION = "extension"
UNKNOWN = "unknown"
ANNOTATION_ORDER = [OUTSIDE, CALLER, EXTENSION, UNKNOWN]

UNREADABLE_REASON = "declaration could not be read"
UNRECORDED_REASON = "labels not recorded"

PACKAGE_STUDY = "submodels-package-study"
CORE_STUDY = "submodels-core-study"
OUTSIDE_COMPUTATIONAL = "tests.executor_functions:computational_double"

PROMPT_SENTINEL = "PROMPT-TEXT-SENTINEL-375"
ENDPOINT_SENTINEL = "endpoint-sentinel-375.example.test"
KEY_VARIABLE_SENTINEL = "GENESIS_KEY_VARIABLE_SENTINEL_375"
PROMPTS = {
    "compose": f"{PROMPT_SENTINEL} compose from {{context}}",
    "judge": f"{PROMPT_SENTINEL} judge from {{context}}",
}

RULES = """\
import random


def score(invocation):
    return {"counter": 111}


def draw(invocation, rng):
    assert isinstance(rng, random.Random)
    return {"counter": 1000 + rng.randint(0, 5)}
"""

RAISING_RULES = 'raise RuntimeError("imported")\n\ndef score(invocation):\n    return {}\n'


# --- helpers ------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _forget_loaded_package_modules() -> Iterator[None]:
    before = set(sys.modules)
    yield
    for name in set(sys.modules) - before:
        if name.startswith(("genesis_package_", "genesis_outside_")) or name == "rules":
            sys.modules.pop(name, None)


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


def _submodels(run: dict[str, Any], build_path: Path | None) -> dict[str, Any]:
    from genesis.methods_summary import submodels

    result = submodels(run, build_path)
    return dict(result)


def _entries(result: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {str(entry["process_id"]): entry for entry in result["processes"]}


def _labels(entry: dict[str, Any]) -> list[str]:
    return [annotation["label"] for annotation in entry["annotations"]]


def _annotation(entry: dict[str, Any], label: str) -> dict[str, Any]:
    matches = [a for a in entry["annotations"] if a["label"] == label]
    assert len(matches) == 1, entry["annotations"]
    return matches[0]


def _build_processes(build: Path) -> list[dict[str, Any]]:
    return list(json.loads((build / "processes.json").read_text()))


def _leaves(value: Any) -> Iterator[Any]:
    if isinstance(value, dict):
        for item in value.values():
            yield from _leaves(item)
    elif isinstance(value, list):
        for item in value:
            yield from _leaves(item)
    else:
        yield value


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _legacy(run: dict[str, Any], *keys: str) -> dict[str, Any]:
    """A copy of ``run`` whose manifest lacks ``keys``, as a run frozen before them."""
    legacy = copy.deepcopy(run)
    for key in keys:
        legacy["manifest"].pop(key, None)
    return legacy


# --- a package with study code --------------------------------------------------


def _code_process(
    process_id: str, reference: str, *, mode: str = "computational"
) -> dict[str, Any]:
    key = "function" if mode == "stochastic" else "entry_point"
    return {
        "id": process_id,
        "executor": {
            "mode": mode,
            # The factor is named here so the compiler sees it read (FACTOR_UNREAD).
            "parameters": {key: reference, "reads_condition": ["condition.factors.policy"]},
        },
        "context_policy": "v",
        "trigger": {"type": "phase", "phase": 0, "repeat": True},
        "state_effects": [{"field": "counter", "op": "set"}],
    }


def _marked(process_id: str = "marked") -> dict[str, Any]:
    return {
        "id": process_id,
        "executor": {"mode": "deterministic", "supplied_at_run_time": True},
        "context_policy": "v",
        "trigger": {"type": "phase", "phase": 0, "repeat": True},
        "state_effects": [{"field": "marks", "op": "set"}],
    }


def _entry(function: str, *, draws_random: bool = False) -> dict[str, Any]:
    return {
        "id": f"rules-{function}",
        "module": "rules",
        "function": function,
        "assumption": f"The {function} rule sets the counter.",
        "draws_random": draws_random,
        "rationale": "No core executor carries this rule.",
        "reads": {"condition": ["condition.factors.policy"]},
        "writes": {"states": ["counter"]},
    }


def _package(
    workspace: Path,
    processes: list[dict[str, Any]],
    entries: list[dict[str, Any]] | None,
    *,
    name: str = "pkg",
    rules: str = RULES,
) -> Path:
    """A package with `code/rules.py`; no declarations file when ``entries`` is None."""
    source = workspace / name
    if source.exists():
        shutil.rmtree(source)
    source.mkdir(parents=True)
    base = {"schema_version": "1.0", "study_id": PACKAGE_STUDY}
    documents: dict[str, dict[str, Any]] = {
        "study": {"title": PACKAGE_STUDY},
        "theory": {"theory_family": "exploratory"},
        "protocol": {
            "time_model": {"type": "rounds", "start": 0, "end": 2},
            "factors": [{"id": "policy", "levels": ["strict", "lenient"]}],
        },
        "outcomes": {"outcomes": []},
        "models": {"models": []},
        "domain": {
            "visibility": [{"id": "v", "allow": ["counter", "marks"]}],
            "states": [
                {"id": "counter", "value_type": "integer", "initial": 0},
                {"id": "marks", "value_type": "integer", "initial": 0},
            ],
        },
        "openness": {"processes": copy.deepcopy(processes)},
    }
    for file_name, value in documents.items():
        (source / f"{file_name}.yaml").write_text(
            yaml.safe_dump({**base, **value}, sort_keys=False)
        )
    (source / "code").mkdir()
    (source / "code" / "rules.py").write_text(rules)
    if entries is not None:
        (source / "code" / "declarations.yaml").write_text(
            yaml.safe_dump(
                {"schema_version": "1.0", "study_id": PACKAGE_STUDY, "functions": entries},
                sort_keys=False,
            )
        )
    return source


def _compile(service: GenesisService, source: Path, name: str = "build") -> Path:
    return Path(service.compile_study(source, f"builds/{name}")["path"])


def _imported_build(service: GenesisService, source: Path, name: str = "build") -> Path:
    """Import, approve and compile, so undeclared package code compiles."""
    service.import_package(source)
    version = int(service.get_specification(PACKAGE_STUDY)["version"])
    service.approve_specification(PACKAGE_STUDY, version, "researcher")
    compiled = service.compile_study(None, f"builds/{name}", specification_id=PACKAGE_STUDY)
    return Path(compiled["path"])


SUPPLY = {"marked": lambda _invocation: {"marks": 1}}


def _completed(
    service: GenesisService,
    build: Path,
    run_id: str = "r",
    overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    service.create_run(
        {
            "id": run_id,
            "study_id": PACKAGE_STUDY,
            "build": str(build),
            "condition_id": "strict",
            "condition": {"id": "strict", "factors": {"policy": "strict"}},
        }
    )
    result = service.execute_run(run_id, executor_overrides=overrides)
    assert result["status"] == "completed", result.get("status")
    run = service.get_run(run_id)
    assert isinstance(run.get("manifest"), dict)
    return run


def _closure_entry(build: Path, function: str) -> dict[str, Any]:
    document = yaml.safe_load((build / "closure" / "code" / "declarations.yaml").read_bytes())
    [entry] = [e for e in document["functions"] if e.get("function") == function]
    return dict(entry)


def _mixed(service: GenesisService) -> tuple[Path, Path, dict[str, Any]]:
    """Declared, outside and caller-supplied code in one run of one build."""
    source = _package(
        service.workspace,
        [
            _code_process("score", "package:rules:score"),
            _code_process("draw", "package:rules:draw", mode="stochastic"),
            _code_process("outside", OUTSIDE_COMPUTATIONAL),
            _marked(),
        ],
        [_entry("score"), _entry("draw", draws_random=True)],
    )
    build = _compile(service, source)
    run = _completed(service, build, overrides=SUPPLY)
    labels = run["manifest"]["code_labels"]
    assert labels["score"]["opaque"] is False
    assert labels["outside"]["outside_code"] is True
    assert labels["marked"]["supplied_by_caller"] is True
    return source, build, run


def _undeclared(service: GenesisService) -> tuple[Path, dict[str, Any]]:
    source = _package(
        service.workspace,
        [
            _code_process("score", "package:rules:score"),
            _code_process("draw", "package:rules:draw", mode="stochastic"),
        ],
        None,
    )
    build = _imported_build(service, source)
    run = _completed(service, build)
    assert run["manifest"]["code_labels"]["score"]["opaque"] is True
    return build, run


def _unreadable(
    service: GenesisService, monkeypatch: pytest.MonkeyPatch
) -> tuple[Path, dict[str, Any]]:
    """A run of a build whose closure declarations file does not parse."""
    from genesis.compiler import StudyCompiler

    source = _package(
        service.workspace, [_code_process("score", "package:rules:score")], [_entry("score")]
    )
    build = _compile(service, source)
    target = build / "closure" / "code" / "declarations.yaml"
    target.parent.chmod(0o755)
    target.chmod(0o644)
    target.write_text("functions: [unclosed\n  - {: :\n")
    monkeypatch.setattr(StudyCompiler, "verify_build", staticmethod(lambda path: True))
    service.create_run({"id": "r", "study_id": PACKAGE_STUDY, "build": str(build)})
    run = service._attach_run_manifest(service.get_run("r"))
    assert run["manifest"]["code_labels"]["score"]["opaque"] == "unknown"
    return build, run


# --- a study with every core executor and an extension ------------------------


class _ScriptedProvider:
    provider = "openai-compatible"

    def __init__(self, **_kwargs: Any) -> None:
        pass

    def generate(self, request: Any) -> ProviderResponse:
        text = json.dumps({"text": "scripted"})
        return ProviderResponse(
            text, self.provider, request.model, "req-scripted", parsed=json.loads(text)
        )


CORE_PROCESSES: list[dict[str, Any]] = [
    {
        "id": "gen",
        "openness_rationale": "x",
        "closure_rationale": "y",
        "executor": {"mode": "generative", "model_profile": "mp"},
        "context_policy": "public",
        "prompt_ref": "compose",
        "outputs": [{"artifact_type": "text", "schema_ref": "eval-out"}],
    },
    {
        "id": "eval",
        "openness_rationale": "x",
        "closure_rationale": "y",
        "executor": {"mode": "semantic-evaluator", "model_profile": "mp"},
        "context_policy": "public",
        "prompt_ref": "judge",
        "outputs": [{"artifact_type": "verdict", "schema_ref": "judge-out"}],
    },
    {
        "id": "decide",
        "executor": {
            "mode": "rule",
            "parameters": {
                "rules": [
                    {
                        "when": {"path": "condition.factors.policy", "op": "eq", "value": "strict"},
                        "outputs": {"flag": True},
                    }
                ]
            },
        },
        "context_policy": "public",
    },
    {
        "id": "move",
        "executor": {
            "mode": "state-transition",
            "parameters": {"operations": [{"op": "set", "state": "counter", "value": 3}]},
        },
        "context_policy": "public",
        "state_effects": [{"field": "counter", "op": "set"}],
    },
    {
        "id": "recorded",
        "executor": {"mode": "recorded_artifact", "parameters": {"outputs": {"report": {}}}},
        "context_policy": "public",
    },
    {"id": "plain", "executor": {}, "context_policy": "public"},
    {
        "id": "probe",
        "executor": {"mode": "extension", "extension_ref": ALPHA},
        "context_policy": "public",
    },
]

CORE_MODES = {
    "gen": "generative",
    "eval": "semantic-evaluator",
    "decide": "rule",
    "move": "state-transition",
    "recorded": "recorded_artifact",
    "plain": "deterministic",
}


def _core(service: GenesisService, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, dict[str, Any]]:
    monkeypatch.setattr("genesis.service.OpenAICompatibleProvider", _ScriptedProvider)
    service.create_model_profile(
        {
            "id": "mp",
            "provider": "openai-compatible",
            "base_url": f"https://{ENDPOINT_SENTINEL}/v1",
            "model": "m1",
            "api_key_env": KEY_VARIABLE_SENTINEL,
        }
    )
    _register(service, ALPHA)
    draft = service.create_specification(
        {
            "id": CORE_STUDY,
            "title": "submodels core",
            "models": [{"id": "mp", "provider": "openai-compatible", "model": "m1"}],
            "processes": copy.deepcopy(CORE_PROCESSES),
            "theory": {"theory_family": "exploratory"},
            "domain": {
                "artifacts": [
                    {"id": "eval-out", "artifact_type": "text"},
                    {"id": "judge-out", "artifact_type": "text"},
                ],
                "states": [{"id": "counter", "value_type": "integer", "initial": 0}],
                "visibility": [{"id": "public", "allow": ["counter"]}],
            },
            "protocol": {
                "time_model": {"type": "rounds", "start": 0, "end": 1},
                "factors": [{"id": "policy", "levels": ["strict", "lenient"]}],
            },
            "outcomes": [],
            "prompts": dict(PROMPTS),
        }
    )
    schemas = service.workspace / ".genesis" / "specifications" / CORE_STUDY / "schemas"
    schemas.mkdir(parents=True, exist_ok=True)
    for schema in ("eval-out", "judge-out"):
        (schemas / f"{schema}.yaml").write_text(
            "type: object\nproperties:\n  text: {type: string}\nrequired: [text]\n"
        )
    revised = service.update_specification(CORE_STUDY, {"description": "schemas"}, draft["version"])
    service.approve_specification(CORE_STUDY, revised["version"], "researcher")
    build = Path(service.compile_study(None, "builds/core", specification_id=CORE_STUDY)["path"])
    service.create_run(
        {
            "id": "core",
            "study_id": CORE_STUDY,
            "build": str(build),
            "condition_id": "strict",
            "condition": {"id": "strict", "factors": {"policy": "strict"}},
        }
    )
    assert service.execute_run("core")["status"] == "completed"
    run = service.get_run("core")
    assert run["manifest"]["model_versions"] == {"mp": "m1"}
    assert ALPHA in run["manifest"]["extensions"]
    return build, run


# --- Criterion 1: the element's shape -----------------------------------------


def test_the_element_has_exactly_its_four_keys_and_sorted_source_lists(
    service: GenesisService,
) -> None:
    _source, build, run = _mixed(service)

    result = _submodels(run, build)

    assert set(result) == {"element", "sources", "unavailable", "processes"}
    assert result["element"] == "Submodels"
    for key in ("sources", "unavailable"):
        assert isinstance(result[key], list)
        assert all(isinstance(name, str) for name in result[key])
        assert result[key] == sorted(result[key])
    assert "processes.json" in result["sources"]
    assert "closure/code/declarations.yaml" in result["sources"]
    assert "run.manifest.code_labels" in result["sources"]
    assert "processes.json" not in result["unavailable"]


def test_a_core_build_lists_the_prompt_templates_among_its_sources(
    service: GenesisService, monkeypatch: pytest.MonkeyPatch
) -> None:
    build, run = _core(service, monkeypatch)

    result = _submodels(run, build)

    assert set(result) == {"element", "sources", "unavailable", "processes"}
    assert result["sources"] == sorted(result["sources"])
    assert result["unavailable"] == sorted(result["unavailable"])
    assert {"processes.json", "prompt_templates.json"} <= set(result["sources"])


# --- Criterion 2: one entry per process, in build order -------------------------


@pytest.mark.parametrize("kind", ["package", "core"])
def test_every_process_appears_once_in_build_order_with_its_recorded_fields(
    service: GenesisService, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    if kind == "package":
        _source, build, run = _mixed(service)
    else:
        build, run = _core(service, monkeypatch)
    processes = _build_processes(build)

    result = _submodels(run, build)

    assert [entry["process_id"] for entry in result["processes"]] == [
        process["id"] for process in processes
    ]
    for process, entry in zip(processes, result["processes"], strict=True):
        assert entry["mode"] == process["executor"]["mode"]
        assert entry["layer"] in LAYERS
        assert isinstance(entry["annotations"], list)
        assert entry["inputs"] == process.get("inputs")
        assert entry["outputs"] == process.get("outputs")
        assert entry["state_effects"] == process.get("state_effects")


# --- Criterion 3: model-backed processes ---------------------------------------


def test_a_model_backed_entry_names_its_profile_model_and_prompt_digest(
    service: GenesisService, monkeypatch: pytest.MonkeyPatch
) -> None:
    build, run = _core(service, monkeypatch)
    templates = json.loads((build / "prompt_templates.json").read_text())

    entries = _entries(_submodels(run, build))

    for process_id, template_id in (("gen", "compose"), ("eval", "judge")):
        entry = entries[process_id]
        assert entry["model_profile"] == "mp"
        assert entry["model"] == "m1"
        digest = _sha256(str(templates[template_id]).encode("utf-8"))
        leaves = list(_leaves(entry))
        assert template_id in leaves, entry
        assert digest in leaves, entry


def test_a_model_the_manifest_does_not_record_is_unknown(
    service: GenesisService, monkeypatch: pytest.MonkeyPatch
) -> None:
    build, run = _core(service, monkeypatch)

    entries = _entries(_submodels(_legacy(run, "model_versions"), build))

    assert entries["gen"]["model"] == "unknown"
    assert entries["eval"]["model"] == "unknown"
    assert entries["gen"]["model_profile"] == "mp"


def test_no_prompt_text_endpoint_base_url_or_key_variable_is_returned(
    service: GenesisService, monkeypatch: pytest.MonkeyPatch
) -> None:
    build, run = _core(service, monkeypatch)

    text = json.dumps(_submodels(run, build))

    for forbidden in (
        PROMPT_SENTINEL,
        ENDPOINT_SENTINEL,
        KEY_VARIABLE_SENTINEL,
        "base_url",
        "api_key_env",
        "compose from",
        "judge from",
    ):
        assert forbidden not in text, forbidden


# --- Criterion 4: no build, or no processes.json --------------------------------


def test_no_build_path_gives_no_processes_and_lists_processes_json_unavailable(
    service: GenesisService,
) -> None:
    _source, _build, run = _mixed(service)

    result = _submodels(run, None)

    assert result["element"] == "Submodels"
    assert result["processes"] == []
    assert "processes.json" in result["unavailable"]
    assert "processes.json" not in result["sources"]
    assert result["unavailable"] == sorted(result["unavailable"])


def test_a_build_without_processes_json_gives_no_processes(
    service: GenesisService, tmp_path: Path
) -> None:
    _source, build, run = _mixed(service)
    copied = tmp_path / "copied-build"
    shutil.copytree(build, copied)
    (copied / "processes.json").chmod(0o644)
    copied.chmod(0o755)
    (copied / "processes.json").unlink()

    result = _submodels(run, copied)

    assert result["processes"] == []
    assert "processes.json" in result["unavailable"]
    assert "processes.json" not in result["sources"]


# --- Criterion 5: the layer table, one test per row -----------------------------


@pytest.mark.parametrize("process_id", list(CORE_MODES))
def test_a_core_executor_is_marked_core_executor_with_no_annotation(
    service: GenesisService, monkeypatch: pytest.MonkeyPatch, process_id: str
) -> None:
    build, run = _core(service, monkeypatch)

    entry = _entries(_submodels(run, build))[process_id]

    assert entry["mode"] == CORE_MODES[process_id]
    assert entry["layer"] == CORE
    assert entry["annotations"] == []
    assert "declaration" not in entry


@pytest.mark.parametrize("process_id", ["score", "draw"])
def test_declared_package_code_is_marked_declared_with_no_annotation(
    service: GenesisService, process_id: str
) -> None:
    _source, build, run = _mixed(service)

    entry = _entries(_submodels(run, build))[process_id]

    assert entry["layer"] == DECLARED
    assert entry["annotations"] == []


@pytest.mark.parametrize("process_id", ["score", "draw"])
def test_undeclared_package_code_is_opaque_with_no_annotation(
    service: GenesisService, process_id: str
) -> None:
    build, run = _undeclared(service)

    entry = _entries(_submodels(run, build))[process_id]

    assert entry["layer"] == OPAQUE
    assert entry["annotations"] == []
    assert "declaration" not in entry


def test_package_code_whose_declaration_could_not_be_read_is_opaque_and_unknown(
    service: GenesisService, monkeypatch: pytest.MonkeyPatch
) -> None:
    build, run = _unreadable(service, monkeypatch)

    entry = _entries(_submodels(run, build))["score"]

    assert entry["layer"] == OPAQUE
    assert _labels(entry) == [UNKNOWN]
    assert entry["annotations"][0]["reason"] == UNREADABLE_REASON
    assert "declaration" not in entry


def test_outside_code_is_opaque_and_annotated_outside_code(service: GenesisService) -> None:
    _source, build, run = _mixed(service)

    entry = _entries(_submodels(run, build))["outside"]

    assert entry["layer"] == OPAQUE
    assert _labels(entry) == [OUTSIDE]


def test_a_caller_supplied_process_is_opaque_and_annotated_supplied_by_the_caller(
    service: GenesisService,
) -> None:
    _source, build, run = _mixed(service)

    entry = _entries(_submodels(run, build))["marked"]

    assert entry["mode"] == "deterministic"
    assert entry["layer"] == OPAQUE
    assert _labels(entry) == [CALLER]


def test_an_extension_is_opaque_and_annotated_extension(
    service: GenesisService, monkeypatch: pytest.MonkeyPatch
) -> None:
    build, run = _core(service, monkeypatch)

    entry = _entries(_submodels(run, build))["probe"]

    assert entry["mode"] == "extension"
    assert entry["layer"] == OPAQUE
    assert _labels(entry) == [EXTENSION]


def test_legacy_outside_code_is_opaque_outside_code_then_unknown(
    service: GenesisService,
) -> None:
    _source, build, run = _mixed(service)

    entry = _entries(_submodels(_legacy(run, "code_labels"), build))["outside"]

    assert entry["mode"] == "computational"
    assert entry["layer"] == OPAQUE
    assert _labels(entry) == [OUTSIDE, UNKNOWN]
    assert entry["annotations"][1]["reason"] == UNRECORDED_REASON


@pytest.mark.parametrize(
    ("process_id", "mode"), [("score", "computational"), ("draw", "stochastic")]
)
def test_legacy_package_code_is_opaque_and_unknown_alone(
    service: GenesisService, process_id: str, mode: str
) -> None:
    _source, build, run = _mixed(service)

    entry = _entries(_submodels(_legacy(run, "code_labels"), build))[process_id]

    assert entry["mode"] == mode
    assert entry["layer"] == OPAQUE
    assert _labels(entry) == [UNKNOWN]
    assert entry["annotations"][0]["reason"] == UNRECORDED_REASON
    assert "declaration" not in entry


def test_every_entry_has_exactly_one_layer_and_annotations_in_the_fixed_order(
    service: GenesisService,
) -> None:
    _source, build, run = _mixed(service)

    for record in (run, _legacy(run, "code_labels")):
        for entry in _submodels(record, build)["processes"]:
            assert isinstance(entry["layer"], str) and entry["layer"] in LAYERS
            labels = _labels(entry)
            assert all(label in ANNOTATION_ORDER for label in labels), labels
            assert labels == sorted(labels, key=ANNOTATION_ORDER.index), labels
            assert len(labels) == len(set(labels)), labels


# --- Criterion 6: what each annotation carries ---------------------------------


def test_outside_code_carries_the_recorded_reference_and_source_digest(
    service: GenesisService,
) -> None:
    _source, build, run = _mixed(service)
    recorded = run["manifest"]["executor_code"]["outside"]

    entry = _entries(_submodels(run, build))["outside"]

    annotation = _annotation(entry, OUTSIDE)
    assert annotation["reference"] == recorded["reference"] == OUTSIDE_COMPUTATIONAL
    assert annotation["source_sha256"] == recorded["source_sha256"]
    assert isinstance(annotation["source_sha256"], str)


def test_outside_code_with_no_executor_code_entry_falls_back_to_the_build_reference(
    service: GenesisService,
) -> None:
    _source, build, run = _mixed(service)

    entries = _entries(_submodels(_legacy(run, "code_labels", "executor_code"), build))

    annotation = _annotation(entries["outside"], OUTSIDE)
    assert annotation["reference"] == OUTSIDE_COMPUTATIONAL
    assert annotation["source_sha256"] is None


def test_a_caller_supplied_annotation_says_a_replay_does_not_reproduce_it(
    service: GenesisService,
) -> None:
    _source, build, run = _mixed(service)

    annotation = _annotation(_entries(_submodels(run, build))["marked"], CALLER)

    assert annotation["replay_reproduces"] is False
    assert annotation.get("replay_unsupplied") is not True


def test_a_replay_child_marks_the_unsupplied_process(service: GenesisService) -> None:
    _source, build, _run = _mixed(service)
    replay = service.replay_run("r", mode=ReplayMode.FULL)
    child = service.get_run(str(replay["run_id"]))
    assert child["status"] == "completed", child["status"]
    assert "marked" in child.get("replay_unsupplied_processes", [])

    entry = _entries(_submodels(child, build))["marked"]

    assert entry["layer"] == OPAQUE
    annotation = _annotation(entry, CALLER)
    assert annotation["replay_reproduces"] is False
    assert annotation["replay_unsupplied"] is True


def test_an_extension_annotation_carries_its_recorded_version_and_hash(
    service: GenesisService, monkeypatch: pytest.MonkeyPatch
) -> None:
    build, run = _core(service, monkeypatch)
    recorded = run["manifest"]["extensions"][ALPHA]

    annotation = _annotation(_entries(_submodels(run, build))["probe"], EXTENSION)

    assert annotation["extension_ref"] == ALPHA
    assert annotation["version"] == recorded["version"]
    assert annotation["integrity_hash"] == recorded["integrity_hash"]


def test_an_extension_the_manifest_does_not_record_has_unknown_version_and_hash(
    service: GenesisService, monkeypatch: pytest.MonkeyPatch
) -> None:
    build, run = _core(service, monkeypatch)

    entry = _entries(_submodels(_legacy(run, "extensions"), build))["probe"]

    assert entry["layer"] == OPAQUE
    annotation = _annotation(entry, EXTENSION)
    assert annotation["extension_ref"] == ALPHA
    assert annotation["version"] == "unknown"
    assert annotation["integrity_hash"] == "unknown"


# --- Criterion 7: the declaration ----------------------------------------------


@pytest.mark.parametrize("function", ["score", "draw"])
def test_declared_package_code_carries_its_closure_declaration_and_digest(
    service: GenesisService, function: str
) -> None:
    _source, build, run = _mixed(service)
    closure = _closure_entry(build, function)
    recorded = run["manifest"]["executor_code"][function]

    entry = _entries(_submodels(run, build))[function]

    declaration = entry["declaration"]
    for field in ("id", "assumption", "rationale", "reads", "writes", "draws_random"):
        assert declaration[field] == closure[field], field
    assert declaration["reads"]["condition"] == ["condition.factors.policy"]
    assert declaration["draws_random"] is (function == "draw")
    digest = declaration.get("declaration_sha256", entry.get("declaration_sha256"))
    assert digest == recorded["declaration_sha256"]


def test_no_entry_but_declared_package_code_carries_a_declaration(
    service: GenesisService,
) -> None:
    _source, build, run = _mixed(service)
    for record in (run, _legacy(run, "code_labels")):
        for entry in _submodels(record, build)["processes"]:
            assert ("declaration" in entry) is (entry["layer"] == DECLARED), entry


def test_a_core_build_has_no_declaration_anywhere(
    service: GenesisService, monkeypatch: pytest.MonkeyPatch
) -> None:
    build, run = _core(service, monkeypatch)

    for entry in _submodels(run, build)["processes"]:
        assert "declaration" not in entry


# --- Criterion 8: the code identity, whatever the layer --------------------------


@pytest.mark.parametrize("process_id", ["score", "draw", "outside"])
def test_a_code_entry_carries_its_recorded_reference_and_source_digest(
    service: GenesisService, process_id: str
) -> None:
    _source, build, run = _mixed(service)
    recorded = run["manifest"]["executor_code"][process_id]

    entry = _entries(_submodels(run, build))[process_id]

    assert entry["code"]["reference"] == recorded["reference"]
    assert entry["code"]["source_sha256"] == recorded["source_sha256"]


def test_undeclared_package_code_carries_its_code_identity(service: GenesisService) -> None:
    build, run = _undeclared(service)
    recorded = run["manifest"]["executor_code"]["score"]

    entry = _entries(_submodels(run, build))["score"]

    assert entry["layer"] == OPAQUE
    assert entry["code"]["reference"] == recorded["reference"]
    assert entry["code"]["source_sha256"] == recorded["source_sha256"]


def test_unreadable_package_code_carries_its_code_identity(
    service: GenesisService, monkeypatch: pytest.MonkeyPatch
) -> None:
    build, run = _unreadable(service, monkeypatch)
    recorded = run["manifest"]["executor_code"]["score"]

    entry = _entries(_submodels(run, build))["score"]

    assert entry["code"]["reference"] == recorded["reference"]
    assert entry["code"]["source_sha256"] == recorded["source_sha256"]


@pytest.mark.parametrize("process_id", ["score", "draw", "outside"])
def test_with_no_executor_code_entry_the_reference_is_the_build_s_and_the_digest_null(
    service: GenesisService, process_id: str
) -> None:
    _source, build, run = _mixed(service)
    reference = run["manifest"]["executor_code"][process_id]["reference"]

    entry = _entries(_submodels(_legacy(run, "code_labels", "executor_code"), build))[process_id]

    assert entry["layer"] == OPAQUE
    assert entry["code"]["reference"] == reference
    assert entry["code"]["source_sha256"] is None


# --- Criterion 9: nothing is imported ------------------------------------------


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
    closure = _closure_entry(build, "score")
    modules_before = set(sys.modules)

    entry = _entries(_submodels(run, build))["score"]

    assert entry["layer"] == DECLARED
    for field in ("id", "assumption", "rationale", "reads", "writes", "draws_random"):
        assert entry["declaration"][field] == closure[field], field
    added = set(sys.modules) - modules_before
    assert not any(
        name.startswith(("genesis_package_", "genesis_outside_")) or name == "rules"
        for name in added
    ), added


def test_an_outside_module_that_raises_on_import_is_never_imported(
    service: GenesisService, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The build's outside reference is pointed at a module that raises on import."""
    _source, build, run = _mixed(service)
    module_dir = tmp_path / "outside-modules"
    module_dir.mkdir()
    (module_dir / "genesis_outside_raising_375.py").write_text(
        'raise RuntimeError("imported")\n\ndef double(invocation):\n    return {}\n'
    )
    monkeypatch.syspath_prepend(str(module_dir))
    copied = tmp_path / "copied-build"
    shutil.copytree(build, copied)
    copied.chmod(0o755)
    target = copied / "processes.json"
    target.chmod(0o644)
    processes = _build_processes(copied)
    for process in processes:
        if process["id"] == "outside":
            process["executor"]["parameters"]["entry_point"] = "genesis_outside_raising_375:double"
    target.write_text(json.dumps(processes))
    legacy = _legacy(run, "code_labels", "executor_code")

    entry = _entries(_submodels(legacy, copied))["outside"]

    assert entry["layer"] == OPAQUE
    assert _labels(entry) == [OUTSIDE, UNKNOWN]
    assert entry["code"]["reference"] == "genesis_outside_raising_375:double"
    assert "genesis_outside_raising_375" not in sys.modules


# --- Criterion 10: the editable package is not a source ------------------------


def _marks(result: dict[str, Any]) -> list[tuple[Any, Any, Any]]:
    return [
        (entry["layer"], entry["annotations"], entry.get("declaration"))
        for entry in result["processes"]
    ]


@pytest.mark.parametrize("change", ["edited", "deleted", "package-removed"])
def test_editing_or_removing_the_editable_package_changes_no_mark(
    service: GenesisService, change: str
) -> None:
    source, build, run = _mixed(service)
    before = _marks(_submodels(run, build))
    editable = source / "code" / "declarations.yaml"
    if change == "edited":
        document = yaml.safe_load(editable.read_text())
        document["functions"] = [
            {**entry, "assumption": "Edited after the run."} for entry in document["functions"]
        ][:1]
        editable.write_text(yaml.safe_dump(document, sort_keys=False))
    elif change == "deleted":
        editable.unlink()
    else:
        shutil.rmtree(source)

    after = _marks(_submodels(run, build))

    assert after == before
    assert [layer for layer, _a, _d in before].count(DECLARED) == 2


# --- Criterion 11: repeatable ---------------------------------------------------


@pytest.mark.parametrize("kind", ["package", "legacy", "core"])
def test_two_calls_give_equal_results_and_change_neither_record_nor_build(
    service: GenesisService, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    if kind == "core":
        build, run = _core(service, monkeypatch)
    else:
        _source, build, run = _mixed(service)
        if kind == "legacy":
            run = _legacy(run, "code_labels")
    record_before = copy.deepcopy(run)
    files_before = {
        str(path.relative_to(build)): _sha256(path.read_bytes())
        for path in sorted(build.rglob("*"))
        if path.is_file()
    }

    first = _submodels(run, build)
    second = _submodels(run, build)

    assert first == second
    assert run == record_before
    assert {
        str(path.relative_to(build)): _sha256(path.read_bytes())
        for path in sorted(build.rglob("*"))
        if path.is_file()
    } == files_before
