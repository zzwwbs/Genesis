"""README Part 1 states the study-code contract, and its examples are what runs (Issue #463).

Slice ``study-code-contract-documented`` (slice 4 of milestone
``authoring-contract-findings``), finding BO of the 2026-12-21 blind-agent test.
README Part 1 §5 gains a subsection, the first ``###`` heading after "Study code:
where it lives and how it is pinned" and before "The ``code/declarations.yaml``
reference", that states the contract between the runtime and a study-code
function. These tests read that subsection, check each statement against
``genesis.runtime``, and run the subsection's own example functions through
``compile_study``, ``create_run`` and ``execute_run`` with no executor override.

How the subsection's fragments are read (the Developer writes to this):

* Every ``python`` block that defines a function starts with a comment line
  ``# code/<module>.py`` and is written, as it stands in ``README.md``, to
  ``code/<module>.py`` of a package in ``tmp_path`` (two blocks naming the same
  module are joined). A ``python`` block that defines no function is executed
  as it stands.
* The ``ProcessResult`` fields are named by a ``ProcessResult(...)`` call in a
  ``python`` block whose keyword names are the fields (for instance each field
  with its default). The call is executed.
* A ``yaml`` block with ``functions`` is ``code/declarations.yaml`` (its
  ``study_id`` is the package's); a ``yaml`` block that is a list of processes
  is ``openness.yaml``'s ``processes``; a ``yaml`` block with ``states``,
  ``artifacts`` or ``visibility`` is part of ``domain.yaml``; an optional
  ``yaml`` block with ``factors`` gives ``protocol.yaml``'s factors. Without it,
  each factor a process names in ``reads_condition`` gets the levels
  ``low`` and ``high``. The test supplies the other package files, and a time
  model of one round (phase 0).
* Every function is bound by one process (``package:<module>:<function>``) and
  one declaration entry.

The examples the subsection must show, each recognised from its text, and what
the test asserts after the run:

* a state reader: a function that reads ``<invocation>.context.data[...]``,
  whose process's policy admits one state (bare or ``state.``) that no example
  writes, and whose process declares one state; that state's committed value is
  the admitted state's initial value (criterion 3);
* a condition reader: a function that reads ``<invocation>.condition`` and
  whose policy admits no ``condition`` path; the states its process declares
  commit different values in two cells of one build (criterion 4);
* a mapping-form and a list-form ``ProcessResult(state_effects=...)`` (a
  literal ``{...}`` and ``[...]``), and a ``stochastic`` function returning a
  plain mapping; each declared state changes from its initial value
  (criterion 5);
* a function returning one ``ProcessResult`` with both ``outputs`` and
  ``state_effects`` whose declaration names an artifact in ``writes.artifacts``;
  the artifact instance is recorded for the run and the state is committed, and
  without that ``writes.artifacts`` entry the run is refused with
  ``PACKAGE_CODE_EFFECT_UNDECLARED`` (criterion 6).

The text checks: the subsection writes ``f(invocation)``, ``f(invocation, rng)``,
``random.Random`` and ``invocation.seed``; ``from genesis.runtime import
ProcessResult`` and each ``status`` value in backticks; both state spellings in
code form (``context.data["state"]["<state>"]`` and ``context.data["<state>"]``)
and that an unadmitted state is absent; ``invocation.condition``,
``invocation.inputs``, "instance id" and ```value```; the list form's
``{field, op, value}`` with ```key``` and every op ``StateStore.apply`` accepts in
backticks; ``PACKAGE_CODE_EFFECT_UNDECLARED`` and ``writes.artifacts``. The §5
**Computational** bullet names the subsection's title (a pointer to it).

At 46a4f84 the subsection does not exist: the first ``###`` heading after
"Study code: where it lives and how it is pinned" is "The
``code/declarations.yaml`` reference", so every case that reads the subsection
fails there, and Part 1 still says a state is written only through
``ProcessResult(state_effects=...)`` (criterion 7).

No provider is called and no network connection is opened: every case refuses
one at the provider opener and at the socket. Every package, workspace and build
is under ``tmp_path``, and no ``.orch/`` file is read (criterion 9).
"""

from __future__ import annotations

import ast
import builtins
import copy
import inspect
import io
import itertools
import os
import random
import re
import socket
import sys
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

import pytest
import yaml

from genesis import providers

ROOT = Path(__file__).resolve().parents[1]
README = ROOT / "README.md"

PART_1 = "# Part 1"
PART_2 = "# Part 2"
SECTION_5 = "## 5. Implementing processes"
STUDY_CODE = "### Study code: where it lives and how it is pinned"
DECLARATIONS_REFERENCE = "### The `code/declarations.yaml` reference"
HEADING = re.compile(r"^#{2,3} .*$", re.MULTILINE)
FENCE = re.compile(r"^```(\w+)\n(.*?)^```", re.MULTILINE | re.S)
MODULE_HEADER = re.compile(r"\A\s*# code/([A-Za-z_][A-Za-z0-9_]*)\.py\b")

STATUSES = ("succeeded", "failed", "skipped")
LIST_OPS = (
    "set",
    "increment",
    "append",
    "put",
    "add-relation",
    "remove-relation",
    "remove",
    "custom",
)
EFFECT_CODE = "PACKAGE_CODE_EFFECT_UNDECLARED"
DEFAULT_LEVELS = ["low", "high"]


# --- fixtures ---------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _forget_loaded_package_modules() -> Iterator[None]:
    before = set(sys.modules)
    yield
    for name in set(sys.modules) - before:
        if name.startswith("genesis_package_"):
            sys.modules.pop(name, None)


@pytest.fixture(autouse=True)
def _no_network(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[str]]:
    """Refuse every connection, at the provider opener and at the socket (criterion 9)."""
    tried: list[str] = []

    def refuse(label: str) -> Callable[..., Any]:
        def refused(*_args: Any, **_kwargs: Any) -> Any:
            tried.append(label)
            raise AssertionError(f"a network connection was attempted ({label})")

        return refused

    monkeypatch.setattr(providers._OPENER, "open", refuse("provider"))
    monkeypatch.setattr(socket.socket, "connect", refuse("socket.connect"))
    monkeypatch.setattr(socket.socket, "connect_ex", refuse("socket.connect_ex"))
    monkeypatch.setattr(socket, "create_connection", refuse("socket.create_connection"))
    yield tried
    assert tried == [], tried


# --- reading README ----------------------------------------------------------------


def _readme() -> str:
    return README.read_text(encoding="utf-8")


def _part_1(text: str | None = None) -> str:
    text = _readme() if text is None else text
    start = text.index(PART_1)
    return text[start : text.index(PART_2, start)]


def _section(heading: str, text: str | None = None) -> str:
    """The body of a heading, to the next ``##`` or ``###`` heading."""
    text = _readme() if text is None else text
    start = text.index(heading) + len(heading)
    rest = text[start:]
    following = HEADING.search(rest)
    return rest if following is None else rest[: following.start()]


def _contract(text: str | None = None) -> tuple[str, str]:
    """The title and body of the subsection right after "Study code: ..."."""
    text = _readme() if text is None else text
    part_1 = _part_1(text)
    start = part_1.index(STUDY_CODE) + len(STUDY_CODE)
    heading = HEADING.search(part_1, start)
    assert heading is not None, "no heading follows the study-code subsection"
    title = heading.group(0)
    assert title.startswith("### "), (
        f"the study-code subsection is followed by {title!r}, not a ### subsection of §5"
    )
    assert title != DECLARATIONS_REFERENCE, (
        "no study-code contract subsection between 'Study code: where it lives and how it "
        "is pinned' and 'The `code/declarations.yaml` reference'"
    )
    assert part_1.index(SECTION_5) < heading.start() < part_1.index(DECLARATIONS_REFERENCE)
    return title, _section(title, part_1)


def _flat(text: str) -> str:
    return " ".join(text.split())


# --- the subsection's fragments -----------------------------------------------------


@dataclass
class Example:
    """One study-code function of the subsection, with what binds it."""

    module: str
    function: str
    node: ast.FunctionDef
    process: dict[str, Any]
    entry: dict[str, Any]

    @property
    def mode(self) -> str:
        return str(self.process["executor"]["mode"])

    @property
    def declared_states(self) -> list[str]:
        names = []
        for effect in self.process.get("state_effects") or []:
            names.append(str(effect["field"] if isinstance(effect, dict) else effect))
        return names


@dataclass
class Fragments:
    modules: dict[str, str] = field(default_factory=dict)
    standalone: list[str] = field(default_factory=list)
    declarations: dict[str, Any] = field(default_factory=dict)
    processes: list[dict[str, Any]] = field(default_factory=list)
    domain: dict[str, list[Any]] = field(default_factory=dict)
    factors: list[dict[str, Any]] | None = None


def _blocks(section: str) -> list[tuple[str, str]]:
    return [(lang, body) for lang, body in FENCE.findall(section)]


def _defines_function(source: str) -> bool:
    return any(
        isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef) for node in ast.parse(source).body
    )


def _fragments(section: str) -> Fragments:
    found = Fragments()
    for lang, body in _blocks(section):
        if lang == "python":
            header = MODULE_HEADER.match(body)
            if header is None:
                assert not _defines_function(body), (
                    "a python block that defines a function must start with "
                    f"'# code/<module>.py':\n{body}"
                )
                found.standalone.append(body)
                continue
            module = header.group(1)
            previous = found.modules.get(module)
            found.modules[module] = body if previous is None else previous + "\n\n" + body
        elif lang == "yaml":
            loaded = yaml.safe_load(body)
            if (
                isinstance(loaded, list)
                and loaded
                and all(isinstance(item, dict) and "executor" in item for item in loaded)
            ):
                found.processes.extend(loaded)
            elif isinstance(loaded, dict) and "functions" in loaded:
                assert not found.declarations, "two code/declarations.yaml blocks"
                found.declarations = loaded
            elif isinstance(loaded, dict) and "factors" in loaded:
                found.factors = list(loaded["factors"])
            elif isinstance(loaded, dict) and {"states", "artifacts", "visibility"} & set(loaded):
                for key in ("states", "artifacts", "visibility"):
                    found.domain.setdefault(key, []).extend(loaded.get(key) or [])
    return found


def _contract_fragments(text: str | None = None) -> Fragments:
    found = _fragments(_contract(text)[1])
    assert found.modules, "the subsection shows no '# code/<module>.py' python block"
    assert found.declarations.get("functions"), "the subsection shows no code/declarations.yaml"
    assert found.processes, "the subsection shows no process fragment"
    assert found.domain.get("states"), "the subsection shows no domain.yaml states"
    return found


def _reference(process: dict[str, Any]) -> str | None:
    parameters = process.get("executor", {}).get("parameters") or {}
    key = "function" if process.get("executor", {}).get("mode") == "stochastic" else "entry_point"
    value = parameters.get(key)
    return str(value) if isinstance(value, str) else None


def _examples(found: Fragments) -> list[Example]:
    bound: dict[tuple[str, str], dict[str, Any]] = {}
    for process in found.processes:
        reference = _reference(process)
        if reference and reference.startswith("package:"):
            _, module, function = reference.split(":")
            assert (module, function) not in bound, f"{reference} is bound twice"
            bound[(module, function)] = process
    entries = {
        (str(entry["module"]), str(entry["function"])): entry
        for entry in found.declarations["functions"]
    }
    examples = []
    for module, source in found.modules.items():
        for node in ast.parse(source).body:
            if not isinstance(node, ast.FunctionDef) or node.name.startswith("_"):
                continue
            key = (module, node.name)
            assert key in bound, f"no process binds package:{module}:{node.name}"
            assert key in entries, f"no declaration entry binds {module}.{node.name}"
            examples.append(Example(module, node.name, node, bound[key], entries[key]))
    assert examples, "the subsection shows no study-code function"
    return examples


def _first_parameter(example: Example) -> str:
    return example.node.args.args[0].arg


def _process_result_calls(node: ast.AST) -> list[ast.Call]:
    calls = []
    for inner in ast.walk(node):
        if isinstance(inner, ast.Call):
            func = inner.func
            name = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", "")
            if name == "ProcessResult":
                calls.append(inner)
    return calls


def _keyword(call: ast.Call, name: str) -> ast.expr | None:
    for keyword in call.keywords:
        if keyword.arg == name:
            return keyword.value
    return None


def _reads_attribute(example: Example, *chain: str) -> bool:
    """Whether the function reads ``<first parameter>.<chain...>``."""
    parameter = _first_parameter(example)
    for inner in ast.walk(example.node):
        node: ast.expr = inner  # type: ignore[assignment]
        names: list[str] = []
        while isinstance(node, ast.Attribute):
            names.append(node.attr)
            node = node.value
        if isinstance(node, ast.Name) and node.id == parameter:
            if tuple(reversed(names))[: len(chain)] == chain:
                return True
    return False


def _policy(found: Fragments, example: Example) -> dict[str, Any]:
    policy_id = example.process.get("context_policy")
    for policy in found.domain.get("visibility", []):
        if policy.get("id") == policy_id:
            return dict(policy)
    raise AssertionError(f"no visibility entry {policy_id!r} for {example.function}")


def _initial(found: Fragments) -> dict[str, Any]:
    return {str(state["id"]): state.get("initial") for state in found.domain["states"]}


def _written_by_any(found: Fragments) -> set[str]:
    written: set[str] = set()
    for process in found.processes:
        for effect in process.get("state_effects") or []:
            written.add(str(effect["field"] if isinstance(effect, dict) else effect))
    return written


def _admitted_states(found: Fragments, example: Example) -> list[tuple[str, str]]:
    """``(allow entry, state id)`` for each state the example's policy admits."""
    states = set(_initial(found))
    admitted = []
    for path in _policy(found, example).get("allow") or []:
        parts = str(path).split(".")
        if parts[0] == "state" and len(parts) == 2 and parts[1] in states:
            admitted.append((str(path), parts[1]))
        elif len(parts) == 1 and parts[0] in states:
            admitted.append((str(path), parts[0]))
    return admitted


# --- the package and the run --------------------------------------------------------


def _factors(found: Fragments) -> list[dict[str, Any]]:
    if found.factors is not None:
        return copy.deepcopy(found.factors)
    named: list[str] = []
    for process in found.processes:
        parameters = process.get("executor", {}).get("parameters") or {}
        for path in parameters.get("reads_condition") or []:
            factor = str(path).removeprefix("condition.factors.")
            if factor not in named:
                named.append(factor)
    return [{"id": factor, "levels": list(DEFAULT_LEVELS)} for factor in named]


def _cells(found: Fragments) -> list[dict[str, Any]]:
    factors = _factors(found)
    cells = []
    for levels in itertools.product(*(factor["levels"] for factor in factors)):
        chosen = {str(f["id"]): level for f, level in zip(factors, levels, strict=True)}
        cell_id = "-".join(f"{name}-{level}" for name, level in chosen.items()) or "base"
        cells.append({"id": cell_id, "factors": chosen})
    return cells


def _write_package(root: Path, found: Fragments, name: str = "pkg") -> Path:
    source = root / name
    source.mkdir(parents=True)
    study_id = str(found.declarations["study_id"])
    base = {"schema_version": "1.0", "study_id": study_id}
    protocol: dict[str, Any] = {"time_model": {"type": "rounds", "start": 0, "end": 0}}
    factors = _factors(found)
    if factors:
        protocol["factors"] = factors
    documents: dict[str, dict[str, Any]] = {
        "study": {"title": study_id},
        "theory": {"theory_family": "exploratory"},
        "protocol": protocol,
        "outcomes": {"outcomes": []},
        "models": {"models": []},
        "domain": copy.deepcopy(found.domain),
        "openness": {"processes": copy.deepcopy(found.processes)},
    }
    for file_name, value in documents.items():
        (source / f"{file_name}.yaml").write_text(
            yaml.safe_dump({**base, **value}, sort_keys=False), encoding="utf-8"
        )
    code = source / "code"
    code.mkdir()
    for module, text in found.modules.items():
        (code / f"{module}.py").write_text(text, encoding="utf-8")
    (code / "declarations.yaml").write_text(
        yaml.safe_dump(found.declarations, sort_keys=False), encoding="utf-8"
    )
    return source


@dataclass
class Run:
    service: Any
    build: Path
    run_id: str
    status: str
    study_id: str

    def state(self) -> dict[str, Any]:
        latest = self.service.persistence.latest_json_state(self.run_id)
        assert latest is not None, f"run {self.run_id} committed no state"
        return dict(latest[1])

    def artifact_ids(self) -> list[str]:
        return sorted(
            str(record["artifact_id"])
            for record in self.service.persistence.list_artifacts(self.run_id)
        )

    def failure(self) -> str:
        executions = self.service.get_run(self.run_id).get("executions") or []
        reason = executions[-1].get("failed_by") if executions else None
        return str(reason)

    def rows(self) -> list[tuple[Any, ...]]:
        return [
            (event.get("kind"), event.get("process_id"), (event.get("metadata") or {}).get("code"))
            for event in self.service.trace_run(self.run_id, evidence=False)
            if event.get("process_id")
        ]


def _runs(tmp_path: Path, found: Fragments, cells: list[dict[str, Any]] | None = None) -> list[Run]:
    """Compile the package once and execute one run per cell, with no override."""
    from genesis.service import GenesisService

    service = GenesisService(tmp_path / "ws")
    source = _write_package(service.workspace, found)
    build = Path(service.compile_study(source, "builds/contract")["path"])
    study_id = str(found.declarations["study_id"])
    runs = []
    for index, cell in enumerate(cells if cells is not None else _cells(found)[:1]):
        run_id = f"r{index}"
        service.create_run(
            {"id": run_id, "study_id": study_id, "build": str(build), "condition": cell}
        )
        try:
            service.execute_run(run_id)
        except Exception:  # noqa: BLE001 - a failed run may raise; the record is read
            pass
        status = str(service.get_run(run_id)["status"])
        runs.append(Run(service, build, run_id, status, study_id))
    return runs


def _completed(run: Run) -> None:
    assert run.status == "completed", (run.status, run.failure(), run.rows())


# --- criterion 1: the signatures and what each mode may return ----------------------


def test_the_signatures_and_returns_are_stated_and_hold(tmp_path: Path) -> None:
    from genesis.runtime import (
        CallableExecutor,
        ProcessInvocation,
        ProcessResult,
        StochasticExecutor,
    )

    _title, section = _contract()
    flat = _flat(section)
    for phrase in ("f(invocation)", "f(invocation, rng)", "random.Random", "invocation.seed"):
        assert phrase in flat, phrase
    for mode in ("`computational`", "`stochastic`"):
        assert mode in flat, mode
    assert "`ProcessResult`" in flat and "mapping" in flat

    # The README's functions take the arguments their mode is called with.
    found = _contract_fragments()
    examples = _examples(found)
    modes = {example.mode for example in examples}
    assert {"computational", "stochastic"} <= modes, modes
    for example in examples:
        expected = 2 if example.mode == "stochastic" else 1
        assert len(example.node.args.args) == expected, (example.function, example.mode)

    # Each statement against the executors.
    invocation = ProcessInvocation(invocation_id="i", run_id="r", process_id="p", seed=11)
    mapped = CallableExecutor(lambda inv: {"x": 1}, "computational").execute(invocation)
    assert isinstance(mapped, ProcessResult) and dict(mapped.outputs) == {"x": 1}
    explicit = ProcessResult(state_effects={"x": 2})
    assert CallableExecutor(lambda inv: explicit, "computational").execute(invocation) is explicit

    seen: list[Any] = []

    def draw(inv: Any, rng: Any) -> dict[str, Any]:
        seen.append(rng)
        return {"x": rng.random()}

    drawn = StochasticExecutor(draw).execute(invocation)
    assert type(seen[0]) is random.Random
    assert dict(drawn.outputs) == {"x": random.Random(11).random()}
    with pytest.raises(TypeError):
        StochasticExecutor(lambda inv, rng: ProcessResult()).execute(invocation)

    # The service binds the README's functions by mode, and every one runs.
    (run,) = _runs(tmp_path, found)
    _completed(run)
    ran = {row[1] for row in run.rows() if row[0] == "process_completed"}
    for example in examples:
        assert example.process["id"] in ran, (example.process["id"], run.rows())


# --- criterion 2: the import and the fields ------------------------------------------


def test_the_process_result_import_resolves_and_names_exactly_its_fields() -> None:
    from genesis.runtime import ProcessResult

    _title, section = _contract()
    assert "from genesis.runtime import ProcessResult" in section
    flat = _flat(section)
    for status in STATUSES:
        assert f"`{status}`" in flat, status

    found = _fragments(section)
    named: list[set[str]] = []
    for block in [*found.standalone, *found.modules.values()]:
        for call in _process_result_calls(ast.parse(block)):
            keywords = {str(keyword.arg) for keyword in call.keywords}
            if len(keywords) == len(fields(ProcessResult)) or "scheduling_effects" in keywords:
                named.append(keywords)
    assert named, "no ProcessResult(...) call in the subsection names its fields"
    assert named[0] == {f.name for f in fields(ProcessResult)}, named[0]

    for block in found.standalone:
        namespace: dict[str, Any] = {}
        exec(compile(block, str(README), "exec"), namespace)  # noqa: S102 - README text
        assert namespace.get("ProcessResult", ProcessResult) is ProcessResult


# --- criterion 3: a state reaches the function at the policy's dotted position ------


def test_a_state_is_read_at_the_stated_spelling_and_is_its_committed_value(
    tmp_path: Path,
) -> None:
    _title, section = _contract()
    flat = _flat(section)
    assert "invocation.context.data" in flat
    assert re.search(r'context\.data\["state"\]\["[^"]+"\]', flat), "no state.<state> spelling"
    assert re.search(r'context\.data\["(?!state")[^"]+"\]', flat), "no bare spelling"
    assert "allow" in flat
    assert any(word in flat for word in ("absent", "not present", "missing")), (
        "the subsection does not say an unadmitted state is absent"
    )

    found = _contract_fragments()
    readers = [
        example
        for example in _examples(found)
        if _reads_attribute(example, "context", "data") and _admitted_states(found, example)
    ]
    assert readers, "no example reads a state the policy admits through invocation.context.data"
    initial = _initial(found)
    written = _written_by_any(found)
    (run,) = _runs(tmp_path, found)
    _completed(run)
    state = run.state()
    for reader in readers:
        ((_path, read),) = _admitted_states(found, reader)
        (target,) = reader.declared_states
        assert read not in written, f"{read} is written by an example, so its value moves"
        assert initial[read] != initial[target], (read, target)
        assert state[target] == initial[read], (reader.function, state)


# --- criterion 4: the condition (and the inputs) -------------------------------------


def test_the_condition_reaches_the_function_whatever_the_policy(tmp_path: Path) -> None:
    _title, section = _contract()
    flat = _flat(section)
    for phrase in ("invocation.condition", "factors", "invocation.inputs", "instance id"):
        assert phrase in flat, phrase
    assert "`value`" in flat

    found = _contract_fragments()
    readers = [example for example in _examples(found) if _reads_attribute(example, "condition")]
    assert readers, "no example reads invocation.condition"
    for reader in readers:
        allow = [str(path) for path in _policy(found, reader).get("allow") or []]
        assert not [path for path in allow if path.startswith("condition")], allow
        assert reader.declared_states, reader.function

    cells = _cells(found)
    assert len(cells) >= 2, cells
    first, second = _runs(tmp_path, found, cells[:2])
    _completed(first)
    _completed(second)
    for reader in readers:
        values = [(first.state()[name], second.state()[name]) for name in reader.declared_states]
        assert any(a != b for a, b in values), (reader.function, cells[:2], values)


# --- criterion 5: both state_effects forms and the outputs-to-state path ------------


def _state_effects_forms(example: Example) -> set[str]:
    forms = set()
    for call in _process_result_calls(example.node):
        value = _keyword(call, "state_effects")
        if isinstance(value, ast.Dict):
            forms.add("mapping")
        elif isinstance(value, ast.List):
            forms.add("list")
    return forms


def _accepted_ops() -> set[str]:
    from genesis.runtime import StateStore

    source = inspect.getsource(StateStore.apply)
    ops = set(re.findall(r'op == "([a-z-]+)"', source))
    for group in re.findall(r"op in \{([^}]*)\}", source):
        ops.update(re.findall(r'"([a-z-]+)"', group))
    return ops


def test_both_state_effects_forms_and_a_stochastic_mapping_write_state(
    tmp_path: Path,
) -> None:
    _title, section = _contract()
    flat = _flat(section)
    assert "`state_effects`" in flat
    assert re.search(r"\{\s*field,\s*op,\s*value", flat) or all(
        f"`{name}`" in flat for name in ("field", "op", "value")
    ), "the list form's {field, op, value} entries are not stated"
    assert "`key`" in flat
    assert set(LIST_OPS) == _accepted_ops(), _accepted_ops()
    for op in LIST_OPS:
        assert f"`{op}`" in flat, op

    found = _contract_fragments()
    examples = _examples(found)
    mapping_form = [e for e in examples if "mapping" in _state_effects_forms(e)]
    list_form = [e for e in examples if "list" in _state_effects_forms(e)]
    stochastic = [e for e in examples if e.mode == "stochastic"]
    assert mapping_form, "no example returns ProcessResult(state_effects={...})"
    assert list_form, "no example returns ProcessResult(state_effects=[...])"
    assert stochastic, "no stochastic example"
    for example in stochastic:
        assert not _process_result_calls(example.node), example.function
        assert example.declared_states, example.function

    initial = _initial(found)
    (run,) = _runs(tmp_path, found)
    _completed(run)
    state = run.state()
    for example in [*mapping_form, *list_form, *stochastic]:
        for name in example.declared_states:
            assert state[name] != initial[name], (example.function, name, state)


# --- criterion 6: an artifact beside a state write -----------------------------------


def _artifact_writers(found: Fragments) -> list[Example]:
    writers = []
    for example in _examples(found):
        both = [
            call
            for call in _process_result_calls(example.node)
            if _keyword(call, "outputs") is not None and _keyword(call, "state_effects") is not None
        ]
        if both and (example.entry.get("writes") or {}).get("artifacts"):
            writers.append(example)
    return writers


def test_an_artifact_is_recorded_beside_a_state_write(tmp_path: Path) -> None:
    _title, section = _contract()
    flat = _flat(section)
    assert EFFECT_CODE in flat
    assert "writes.artifacts" in flat or ("`writes`" in flat and "artifacts" in flat)

    found = _contract_fragments()
    writers = _artifact_writers(found)
    assert writers, "no example returns outputs and state_effects with a declared artifact"
    catalogue = {str(artifact["id"]) for artifact in found.domain.get("artifacts", [])}
    initial = _initial(found)
    (run,) = _runs(tmp_path, found)
    _completed(run)
    state = run.state()
    recorded = run.artifact_ids()
    for writer in writers:
        for artifact in writer.entry["writes"]["artifacts"]:
            assert artifact in catalogue, (artifact, catalogue)
            assert any(rid.startswith(f"{artifact}-") for rid in recorded), (artifact, recorded)
        for name in writer.declared_states:
            assert state[name] != initial[name], (writer.function, name, state)


def test_an_artifact_the_declaration_does_not_name_is_refused(tmp_path: Path) -> None:
    found = _contract_fragments()
    writers = _artifact_writers(found)
    assert writers, "no example returns outputs and state_effects with a declared artifact"
    writer = writers[0]
    artifacts = list(writer.entry["writes"]["artifacts"])
    for entry in found.declarations["functions"]:
        if entry["module"] == writer.module and entry["function"] == writer.function:
            entry["writes"] = {**entry["writes"], "artifacts": []}
    (run,) = _runs(tmp_path, found)
    assert run.status == "failed", (run.status, run.rows())
    assert EFFECT_CODE in run.failure(), run.failure()
    recorded = run.artifact_ids()
    for artifact in artifacts:
        assert not any(rid.startswith(f"{artifact}-") for rid in recorded), recorded


# --- criterion 7: no passage says a state is written only through state_effects -----


def test_part_1_no_longer_says_a_state_is_written_only_through_state_effects() -> None:
    part_1 = _flat(_part_1())
    assert not re.search(r"state is written only through", part_1, re.IGNORECASE), (
        "README Part 1 still says a state is written only through ProcessResult(state_effects=...)"
    )
    assert not re.search(r"only through `?ProcessResult\(state_effects", part_1), part_1
    title, _section_body = _contract()
    name = title.removeprefix("### ").strip()
    bullets = [
        line for line in _section(SECTION_5).splitlines() if line.startswith("- **Computational**")
    ]
    assert len(bullets) == 1, bullets
    assert name in bullets[0], f"the Computational bullet does not point to {name!r}"


# --- criterion 8: every python block is the text that runs ---------------------------


def test_every_python_block_is_extracted_and_is_what_the_run_loads(tmp_path: Path) -> None:
    _title, section = _contract()
    python_blocks = [body for lang, body in _blocks(section) if lang == "python"]
    assert python_blocks, "the subsection shows no python block"
    found = _contract_fragments()
    accounted = len(found.standalone) + sum(
        len(MODULE_HEADER.findall(text)) for text in found.modules.values()
    )
    assert accounted == len(python_blocks)
    readme = _readme()
    for block in python_blocks:
        assert block in readme

    (run,) = _runs(tmp_path, found)
    _completed(run)
    for module, text in found.modules.items():
        closure = run.build / "closure" / "code" / f"{module}.py"
        assert closure.read_text(encoding="utf-8") == text, module
    executor_code = (run.service.get_run(run.run_id).get("manifest") or {}).get("executor_code")
    assert executor_code, "the run manifest records no executor code"
    references = str(executor_code)
    for example in _examples(found):
        assert f"package:{example.module}:{example.function}" in references, example.function


# --- criterion 9: offline, isolated, and nothing read from .orch/ --------------------


def test_the_examples_run_offline_inside_tmp_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, _no_network: list[str]
) -> None:
    found = _contract_fragments()
    orch = (ROOT / ".orch").resolve()
    scratch = tmp_path.resolve()
    opened: list[tuple[str, str]] = []
    real_open = builtins.open

    def watched(file: Any, mode: str = "r", *args: Any, **kwargs: Any) -> Any:
        if isinstance(file, str | bytes | os.PathLike):
            opened.append((os.fsdecode(file), mode))
        return real_open(file, mode, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", watched)
    monkeypatch.setattr(io, "open", watched)
    (run,) = _runs(tmp_path, found)
    monkeypatch.undo()
    _completed(run)

    assert _no_network == []
    assert opened, "the spy saw no file opened"
    for name, mode in opened:
        path = Path(name).resolve()
        # The runner's temporary directory may itself sit under .orch/run/.
        inside_scratch = path.is_relative_to(scratch)
        assert inside_scratch or not path.is_relative_to(orch), f"read {path} under .orch/"
        if any(flag in mode for flag in "wax+") and name != os.devnull:
            assert inside_scratch, f"wrote {path} outside tmp_path"
    assert Path(run.service.workspace).resolve().is_relative_to(scratch)
    assert run.build.resolve().is_relative_to(scratch)


# --- criterion 10: the pin is live ---------------------------------------------------


def _other_spelling(source: str, state: str) -> str:
    stated = f'.context.data["state"]["{state}"]'
    bare = f'.context.data["{state}"]'
    if stated in source:
        return source.replace(stated, bare)
    assert bare in source, f"the reader does not read {state} through context.data"
    return source.replace(bare, stated)


def test_reading_the_other_spelling_changes_the_result(tmp_path: Path) -> None:
    found = _contract_fragments()
    readers = [
        example
        for example in _examples(found)
        if _reads_attribute(example, "context", "data") and _admitted_states(found, example)
    ]
    assert readers, "no example reads a state through invocation.context.data"
    reader = readers[0]
    ((_path, read),) = _admitted_states(found, reader)
    (target,) = reader.declared_states
    initial = _initial(found)

    readme = _readme()
    _title, section = _contract(readme)
    (original,) = [
        body
        for lang, body in _blocks(section)
        if lang == "python" and re.search(rf"^def {reader.function}\(", body, re.MULTILINE)
    ]
    mutated_readme = readme.replace(original, _other_spelling(original, read), 1)
    assert mutated_readme != readme
    mutated = _contract_fragments(mutated_readme)
    (run,) = _runs(tmp_path, mutated)
    if run.status == "completed":
        assert run.state()[target] != initial[read], run.state()
    else:
        assert run.status == "failed", run.status
