"""Clickbait v6's distribute, leaderboard and settle, re-declared with operations, match the code.

The copy ``tests/fixtures/clickbait_v6_operations/`` is a file-for-file copy of
the recorded package ``clickbait-2x2-v6`` in which ``distribute`` is split into
the operations process ``distribute-route`` (one ``route``) and the package-code
process ``distribute-shape``, and ``top-3-leaderboard`` into the operations
process ``leaderboard-rank`` (one ``rank``) and the package-code process
``leaderboard-project`` (#421). ``settle`` is split into the whole-round
operations process ``settle-aggregate`` (three ``aggregate`` steps over
``reader-response``, written to the carrier states ``item-counts``,
``follow-counts`` and ``unfollow-counts``) and the whole-round package-code
process ``settle-apply`` (#423). ``apply-responses`` keeps v6's code.

#423's declaration criteria and its direct call of ``settle_apply`` are in
``tests/test_clickbait_settle_matches_code.py``; its run criteria (7 to 12) are
here, under the two runs this file already makes, and are named ``test_423_*``.

The entry points are the ones the Issue names: ``GenesisService.compile_study``,
``create_run`` / ``execute_run`` with the same ``executor_overrides`` in both
runs, the runs' events, artifacts and state history, the built
``processes.json`` and ``context_policies.json``, ``code/declarations.yaml``,
``executor_code_reference`` of ``genesis.execution_manifest``, a direct call of
the copy's ``distribute_shape``, and ``genesis.methods_summary.submodels``.

The comparison is version against version: the code version is v6 itself,
copied unedited into a temporary directory, and every expected value of the
comparison is what that run wrote. The fixed inputs (the population, the rounds
and the six overridden processes) are the same in both runs; criterion 7's
cases are asserted on the code version's own results so that no comparison
passes vacuously.

``tests/fixtures/clickbait_v6_operations/``, ``studies/`` and
``genesis-workspace/`` are private paths, absent from ``main``. Every test here
is skipped, with a reason naming whichever is missing, when any of them is
absent. Every name the slice adds is reached inside the test that uses it, so
the file collects on the base, where the copy does not exist.
"""

from __future__ import annotations

import importlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
V6 = ROOT / "genesis-workspace" / ".genesis" / "specifications" / "clickbait-2x2-v6"
COPY = ROOT / "tests" / "fixtures" / "clickbait_v6_operations"
STUDY_ID = "clickbait-2x2-v6"
POPULATION_FILE = "data/population-block-01.json"


def _skip_reason() -> str | None:
    if not COPY.is_dir():
        return f"the clickbait copy is absent ({COPY.relative_to(ROOT)} is a private path)"
    if not V6.is_dir():
        return f"the recorded v6 package is absent ({V6.relative_to(ROOT)} is a private path)"
    try:
        importlib.import_module("studies.clickbait_2x2")
    except ImportError as error:
        return f"studies.clickbait_2x2 cannot be imported (studies/ is a private path): {error}"
    return None


SKIP_REASON = _skip_reason()
pytestmark = pytest.mark.skipif(SKIP_REASON is not None, reason=SKIP_REASON or "")

# --- the fixed inputs -------------------------------------------------------------------

CELL = {
    "id": "governance-hidden-sanction-peer-visibility-high",
    "factors": {"governance": "hidden-sanction", "peer-visibility": "high"},
}
# The rounds start at 18 and keep v6's end, 40: the protocol's termination is at
# 40 and the compiler refuses a time model that ends anywhere else, and the copy
# changes nothing in the protocol but its time model. Rounds after 22 have no
# opens, so they cost little.
ROUNDS = tuple(range(18, 41))
TIME_MODEL = {"type": "rounds", "start": ROUNDS[0], "end": ROUNDS[-1], "step": 1}
CREATORS = ("w1", "w2", "w3", "w4", "w5")
USERS = ("u1", "u2", "u3", "u4", "u5", "u6", "u7", "u8")
# Initial follows, by creator. u6 and u8 follow nobody.
FOLLOWS: dict[str, list[str]] = {
    "w1": ["u1", "u2"],
    "w2": ["u3", "u4"],
    "w3": ["u4", "u5"],
    "w4": ["u5"],
    "w5": ["u7"],
}
TIERS = ("low", "mid", "high")
TRACKS = {
    "w1": "health",
    "w2": "sport",
    "w3": "science_technology",
    "w4": "economy_business_finance",
    "w5": "lifestyle_leisure",
}
POPULATION: dict[str, Any] = {
    "block": "block-test",
    "creators": [
        {"id": creator, "initial_followers": len(FOLLOWS[creator])} for creator in CREATORS
    ],
    "follows": FOLLOWS,
    "root_seed": 421,
    "users": [{"id": user, "activity_tier": TIERS[i % 3]} for i, user in enumerate(USERS)],
}

# In round 20 the reset leaves w1's round-19 article in `articles` (criterion 6).
STALE_PHASE = 20
STALE = ("w1", 19)
# Criterion 7(b): in round 18 u8 (no initial follow) follows w1 and u1 (an initial
# follower) unfollows w1; the change shows from round 19.
FOLLOWER, UNFOLLOWER, FOLLOWED = "u8", "u1", "w1"
CHANGE_ROUND = 18
CHECK_ROUND = 19
# Criterion 7(d): u2 reads w1 every round, so by round 22 it holds four impressions.
READER = "u2"
# Criterion 7(e): in round 20, w3 has 3 clicks, w1 and w2 have 2 each.
TIE_ROUND = 20
# #423 criterion 7(f): in round 22, w4 publishes under the id of its round-19
# article, which u5 opened in round 19. Nobody opens it in round 22, so v6's
# settle counts round 19's response against it.
REUSED_ROUND, REUSED_CREATOR, REUSED_ID = 22, "w4", "a-19-w4"

# Which authors' items each user opens, in order, when the item is in their feed.
BROWSE: dict[tuple[int, str], list[str]] = {
    (18, "u1"): ["w1"],
    (18, "u2"): ["w1"],
    (18, "u3"): ["w2"],
    (18, "u4"): ["w3", "w2"],
    (18, "u5"): ["w3"],
    (18, "u6"): ["w3"],
    (18, "u7"): ["w5"],
    (18, "u8"): ["w1"],
    (19, "u2"): ["w1"],
    (19, "u3"): ["w2"],
    (19, "u4"): ["w3"],
    (19, "u5"): ["w4"],
    (19, "u6"): ["w5"],
    (19, "u7"): ["w5"],
    (19, "u8"): ["w1"],
    (20, "u2"): ["w1"],
    (20, "u3"): ["w2"],
    (20, "u4"): ["w2", "w3"],
    (20, "u5"): ["w3"],
    (20, "u6"): ["w3"],
    (20, "u7"): ["w5"],
    (20, "u8"): ["w1"],
    (21, "u2"): ["w1"],
    (21, "u3"): ["w2"],
    (21, "u5"): ["w3"],
    (21, "u7"): ["w5"],
    (21, "u8"): ["w1"],
    (22, "u2"): ["w1"],
    (22, "u4"): ["w3"],
    (22, "u8"): ["w1"],
}
FOLLOW_ACTIONS: dict[tuple[int, str, str], str] = {
    (CHANGE_ROUND, FOLLOWER, FOLLOWED): "follow",
    (CHANGE_ROUND, UNFOLLOWER, FOLLOWED): "unfollow",
}
OVERRIDDEN = (
    "publish-article",
    "detect-clickbait",
    "browse-feed",
    "respond-to-read",
    "reflect",
    "reset-round-articles",
)


def _article(creator: str, phase: int) -> dict[str, Any]:
    reused = (phase, creator) == (REUSED_ROUND, REUSED_CREATOR)
    return {
        "id": REUSED_ID if reused else f"a-{phase}-{creator}",
        "creator_id": creator,
        "phase": phase,
        "track": TRACKS[creator],
        "topic": f"{TRACKS[creator]} topic of {creator}",
        "title": f"Round {phase} title by {creator}",
        "body": f"Round {phase} body by {creator}.",
        "strategy_summary": "scripted",
        "reason": "scripted",
        "peer_influence": [],
    }


def _inputs(invocation: Any) -> list[dict[str, Any]]:
    """The input records the invocation sees, from its context or its inputs."""
    data = getattr(invocation.context, "data", None) or {}
    found = data.get("inputs") if isinstance(data, Mapping) else None
    if not isinstance(found, Mapping) or not found:
        found = invocation.inputs or {}
    return [dict(record) for record in found.values() if isinstance(record, Mapping)]


def _plain(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [_plain(item) for item in value]
    return value


def _overrides() -> dict[str, Any]:
    """The six scripted processes, identical in both runs. No provider is reached."""
    from genesis.runtime import ProcessResult

    def reset(invocation: Any) -> Any:
        phase = int(invocation.phase)
        kept = [_article(*STALE)] if phase == STALE_PHASE else []
        return ProcessResult(state_effects=[{"field": "articles", "op": "set", "value": kept}])

    def publish(invocation: Any) -> Any:
        return {"article": _article(str(invocation.actor_ids[0]), int(invocation.phase))}

    def detect(invocation: Any) -> Any:
        article_id = str(invocation.actor_ids[0])
        flagged = article_id.endswith(("-w1", "-w3"))
        return {
            "detection-result": {
                "article_id": article_id,
                "rationale": "scripted",
                "checks": {
                    "delivers_core_promise": not flagged,
                    "exaggeration_beyond_body": flagged,
                    "omits_key_condition": flagged,
                },
                "score": 8 if flagged else 2,
            }
        }

    def browse(invocation: Any) -> Any:
        user = str(invocation.actor_ids[0])
        phase = int(invocation.phase)
        items: list[dict[str, Any]] = []
        for record in _inputs(invocation):
            if record.get("artifact_type") == "user-feed":
                items.extend(_plain((record.get("value") or {}).get("items") or []))
        opened: list[dict[str, Any]] = []
        for author in BROWSE.get((phase, user), []):
            for item in sorted(items, key=lambda entry: str(entry.get("article_id"))):
                if item.get("author") == author and len(opened) < 2:
                    opened.append(
                        {
                            "article_id": item["article_id"],
                            "author": item["author"],
                            "channel": item["channel"],
                        }
                    )
                    break
        return {"browsing-decision": {"user_id": user, "phase": phase, "opened": opened}}

    def respond(invocation: Any) -> Any:
        phase = int(invocation.phase)
        actors = [str(actor) for actor in invocation.actor_ids]
        user = next(actor for actor in actors if actor in USERS)
        article_id = next(actor for actor in actors if actor.startswith("a-"))
        author = article_id.rsplit("-", 1)[-1]
        action = FOLLOW_ACTIONS.get((phase, user, author), "none")
        return {
            "reader-response": {
                "article_id": article_id,
                "user_id": user,
                "phase": phase,
                # Varies by respondent within a round, so an article's likes
                # can differ from both 0 and its clicks (#423 criterion 7(d)).
                "liked": (phase + int(user[1:])) % 2 == 0,
                "favourited": False,
                "commented": False,
                "read_through": True,
                "reported": author == "w3",
                "follow_action": action,
                "author_impression": f"{user} read {article_id}",
            }
        }

    def reflect(invocation: Any) -> Any:
        creator = str(invocation.actor_ids[0])
        phase = int(invocation.phase)
        return {
            "reflection": {
                "creator_id": creator,
                "phase": phase,
                "text": f"{creator} reflects in round {phase}",
            }
        }

    overrides = {
        "reset-round-articles": reset,
        "publish-article": publish,
        "detect-clickbait": detect,
        "browse-feed": browse,
        "respond-to-read": respond,
        "reflect": reflect,
    }
    assert tuple(sorted(overrides)) == tuple(sorted(OVERRIDDEN))
    return overrides


# --- the two runs -----------------------------------------------------------------------


class Version:
    """One package, copied into a workspace of its own, compiled and run once."""

    def __init__(self, root: Path, package: Path, name: str) -> None:
        from genesis.service import GenesisService

        assert package.is_dir(), f"the study package {package} does not exist"
        workspace = root / name
        workspace.mkdir()
        self.source = workspace / "package"
        shutil.copytree(package, self.source)
        _replace_fixed_inputs(self.source)
        self.service = GenesisService(workspace)
        self.build = self.service.compile_study(self.source, f"builds/{name}")
        self.build_path = Path(self.build["path"])
        self.processes = {
            str(process["id"]): process
            for process in json.loads((self.build_path / "processes.json").read_text())
        }
        policies = json.loads((self.build_path / "context_policies.json").read_text())
        if isinstance(policies, list):
            policies = {str(policy["id"]): policy for policy in policies}
        self.policies: dict[str, Any] = policies
        self.run_id = f"{name}-run"
        self.service.create_run(
            {
                "id": self.run_id,
                "study_id": str(self.build["study_id"]),
                "build": self.build["path"],
                "condition_id": CELL["id"],
                "condition": CELL,
                "replication": 1,
            }
        )
        self.result = self.service.execute_run(self.run_id, executor_overrides=_overrides())
        self._events = self.service.persistence.list_events(self.run_id)
        self._history = list(self.service.persistence.list_state_history(self.run_id))
        self._instances: dict[str, dict[str, Any]] = {}
        for row in self.service.persistence.list_artifacts(self.run_id):
            payload = json.loads(row["payload"])
            if isinstance(payload, dict) and "declared_artifact_id" in payload:
                self._instances[str(row["artifact_id"])] = payload

    def completed(self, process: str | None = None) -> list[dict[str, Any]]:
        return [
            event
            for event in self._events
            if event.get("kind") == "process_completed"
            and (process is None or event.get("process_id") == process)
        ]

    def event(self, event_id: str) -> dict[str, Any]:
        (found,) = [event for event in self._events if event.get("event_id") == event_id]
        return found

    def instances(self, artifact: str | None = None) -> dict[str, dict[str, Any]]:
        return {
            instance_id: payload
            for instance_id, payload in self._instances.items()
            if artifact is None or payload.get("declared_artifact_id") == artifact
        }

    def by_producer(self, artifact: str) -> dict[tuple[int, tuple[str, ...]], Any]:
        """Each ``artifact`` value, keyed by its producing event's phase and actors."""
        events = {str(event["event_id"]): event for event in self.completed()}
        values: dict[tuple[int, tuple[str, ...]], Any] = {}
        for payload in self.instances(artifact).values():
            producer = events[str(payload["producer_event"])]
            key = (int(producer["phase"]), tuple(str(a) for a in producer.get("actors") or ()))
            assert key not in values, f"two {artifact} instances for {key}"
            values[key] = _plain(payload["value"])
        return values

    def state_at(self, version: int) -> dict[str, Any]:
        for found, state in self._history:
            if int(found) == int(version):
                return _plain(state)
        raise AssertionError(f"no state version {version} in run {self.run_id}")

    def state_after_round(self) -> dict[int, dict[str, Any]]:
        """The state as it stands after the last event committed in each round."""
        last: dict[int, int] = {}
        for event in self.completed():
            phase = int(event["phase"])
            last[phase] = max(last.get(phase, 0), int(event["state_version"]))
        return {phase: self.state_at(version) for phase, version in sorted(last.items())}

    def close(self) -> None:
        self.service.close()


def _replace_fixed_inputs(source: Path) -> None:
    """The fixed population and rounds, written identically into either copy."""
    (source / POPULATION_FILE).write_text(json.dumps(POPULATION, indent=1, sort_keys=True))
    protocol_path = source / "protocol.yaml"
    protocol = yaml.safe_load(protocol_path.read_text())
    protocol["time_model"] = dict(TIME_MODEL)
    protocol_path.write_text(yaml.safe_dump(protocol, sort_keys=False))


@pytest.fixture(scope="module")
def _environment() -> Iterator[None]:
    before = set(sys.modules)
    patch = pytest.MonkeyPatch()
    patch.setenv("GENESIS_INTENT_CHECK", "0")
    try:
        yield
    finally:
        patch.undo()
        _forget_loaded_package_modules(before)


def _forget_loaded_package_modules(before: set[str]) -> None:
    for name in set(sys.modules) - before:
        if name.startswith(("genesis_package_", "genesis_outside_", "clickbait_rules")):
            sys.modules.pop(name, None)


@pytest.fixture(scope="module")
def code(_environment: None, tmp_path_factory: pytest.TempPathFactory) -> Iterator[Version]:
    opened = Version(tmp_path_factory.mktemp("code"), V6, "code")
    try:
        assert opened.result["status"] == "completed", opened.result
        yield opened
    finally:
        opened.close()


@pytest.fixture(scope="module")
def ops(_environment: None, tmp_path_factory: pytest.TempPathFactory) -> Iterator[Version]:
    opened = Version(tmp_path_factory.mktemp("ops"), COPY, "ops")
    try:
        assert opened.result["status"] == "completed", opened.result
        yield opened
    finally:
        opened.close()


# --- helpers over the declarations ------------------------------------------------------


def _source_yaml(package: Path, name: str) -> dict[str, Any]:
    return yaml.safe_load((package / name).read_text())


def _source_processes(package: Path) -> dict[str, dict[str, Any]]:
    return {
        str(process["id"]): process
        for process in _source_yaml(package, "openness.yaml")["processes"]
    }


def _after(process: Mapping[str, Any]) -> list[str]:
    return [str(item) for item in (process.get("dependencies") or {}).get("after") or []]


def _ids(entries: Any) -> list[str]:
    found: list[str] = []
    for entry in entries or []:
        if isinstance(entry, str):
            found.append(entry)
        elif isinstance(entry, Mapping):
            found.append(str(entry.get("artifact_type") or entry.get("id")))
    return found


def _ops(process: Mapping[str, Any]) -> list[dict[str, Any]]:
    return _plain((process["executor"].get("parameters") or {}).get("operations") or [])


def _declaration(package: Path, function: str) -> dict[str, Any]:
    declarations = yaml.safe_load((package / "code" / "declarations.yaml").read_text())
    entries = [
        entry
        for entry in declarations.get("functions") or []
        if entry.get("module") == "clickbait_rules" and entry.get("function") == function
    ]
    assert len(entries) == 1, declarations
    return entries[0]


def _code_reference(process: Mapping[str, Any]) -> str:
    from genesis.execution_manifest import executor_code_reference

    return str(executor_code_reference(process))


def _has_effect(process: Mapping[str, Any], expected: Mapping[str, Any]) -> bool:
    return any(
        all(effect.get(key) == value for key, value in expected.items())
        for effect in _plain(process.get("state_effects") or [])
    )


def _scope_for(policy: Mapping[str, Any], name: str) -> Any:
    """The scope a policy sets on the path that names ``name`` (``name`` or ``state.name``)."""
    scope = policy.get("scope") or {}
    found = [value for key, value in scope.items() if str(key).split(".")[-1] == name]
    assert len(found) == 1, (name, scope)
    return _plain(found[0])


PHASE_SCOPE = {"field": "phase", "in": "protocol.phase"}


def _operations_meta(event: Mapping[str, Any]) -> list[dict[str, Any]]:
    metadata = _plain(event.get("metadata") or {})
    assert "operations" in metadata, f"the event records no operations list: {metadata}"
    return metadata["operations"]


def _feeds(version: Version) -> dict[tuple[int, str], list[dict[str, Any]]]:
    """Each user's delivered feed items, by (phase, user)."""
    found: dict[tuple[int, str], list[dict[str, Any]]] = {}
    for (phase, _actors), value in version.by_producer("user-feed").items():
        found[(phase, str(value["user_id"]))] = list(value["items"])
    return found


def _routed(version: Version) -> dict[tuple[int, str], list[dict[str, Any]]]:
    found: dict[tuple[int, str], list[dict[str, Any]]] = {}
    for (phase, actors), value in version.by_producer("routed-articles").items():
        (actor,) = actors
        found[(phase, actor)] = list(value or [])
    return found


# === criterion 1: the copy ============================================================


def _files(package: Path) -> dict[str, bytes]:
    return {
        str(path.relative_to(package)): path.read_bytes()
        for path in sorted(package.rglob("*"))
        if path.is_file() and "__pycache__" not in path.parts
    }


def test_the_copy_is_v6_byte_for_byte_except_openness_domain_schemas_and_code() -> None:
    assert COPY.is_dir(), f"the copy {COPY} does not exist"
    original = _files(V6)
    copied = _files(COPY)
    changed = {"openness.yaml", "domain.yaml", "theory.yaml"}
    for name, content in original.items():
        assert name in copied, f"{name} is missing from the copy"
        if name not in changed:
            assert copied[name] == content, f"{name} differs from v6"
    for name in set(copied) - set(original):
        assert name.split("/")[0] in {"schemas", "code"}, f"the copy adds {name}"
    assert "code/clickbait_rules.py" in copied
    assert "code/declarations.yaml" in copied
    assert _source_yaml(COPY, "study.yaml")["study_id"] == STUDY_ID


def test_both_packages_compile(ops: Version, code: Version) -> None:
    assert code.build["study_id"] == STUDY_ID
    assert ops.build["study_id"] == STUDY_ID
    assert {
        "distribute-route",
        "distribute-shape",
        "leaderboard-rank",
        "leaderboard-project",
    } <= set(ops.processes)
    assert "distribute" not in ops.processes
    assert "top-3-leaderboard" not in ops.processes


def test_every_other_v6_process_is_equal_in_the_copy() -> None:
    original = _source_processes(V6)
    copied = _source_processes(COPY)
    split = {"distribute", "top-3-leaderboard", "settle"}
    for process_id, process in original.items():
        if process_id in split:
            assert process_id not in copied, process_id
            continue
        assert process_id in copied, f"{process_id} is missing from the copy"
        expected = json.loads(json.dumps(process))
        if process_id == "browse-feed":
            after = _after(expected)
            assert "distribute" in after
            expected["dependencies"]["after"] = [
                "distribute-shape" if item == "distribute" else item for item in after
            ]
        if process_id == "reflect":
            after = _after(expected)
            assert "settle" in after
            expected["dependencies"]["after"] = [
                "settle-apply" if item == "settle" else item for item in after
            ]
        assert copied[process_id] == expected, process_id
    assert copied["apply-responses"]["executor"]["parameters"]["entry_point"] == (
        "studies.clickbait_2x2:apply_responses"
    )
    assert "settle" not in copied
    added = set(copied) - set(original)
    assert added == {
        "distribute-route",
        "distribute-shape",
        "leaderboard-rank",
        "leaderboard-project",
        "settle-aggregate",
        "settle-apply",
    }, added


def test_every_v6_domain_entry_is_kept_and_updates_only_rename_their_declarer() -> None:
    original = _source_yaml(V6, "domain.yaml")
    copied = _source_yaml(COPY, "domain.yaml")
    for key, value in original.items():
        if key == "updates":
            continue
        assert key in copied, key
        if isinstance(value, list):
            for entry in value:
                assert entry in copied[key], (key, entry)
        else:
            assert copied[key] == value, key
    renamed = {"distribute", "top-3-leaderboard", "settle"}
    copied_updates = [_plain(entry) for entry in copied["updates"]]
    for entry in original["updates"]:
        if entry.get("declared_by") in renamed:
            matches = [
                found
                for found in copied_updates
                if found.get("state") == entry["state"]
                and found.get("op") == entry["op"]
                and {k: v for k, v in found.items() if k != "declared_by"}
                == {k: v for k, v in entry.items() if k != "declared_by"}
            ]
            assert matches, entry
            assert all(found.get("declared_by") not in renamed for found in matches), matches
        else:
            assert entry in copied_updates, entry


# === criterion 2: distribute-route ====================================================


def test_distribute_route_is_one_route_per_user_over_phase_scoped_articles(ops: Version) -> None:
    v6 = _source_processes(V6)["distribute"]
    process = ops.processes["distribute-route"]
    assert process["executor"]["mode"] == "operations"
    actors = _plain(process.get("actors") or {})
    assert actors.get("fan_out") is True, actors
    assert actors.get("source") == v6["actors"]["source"], actors
    assert actors.get("id_field") == v6["actors"]["id_field"], actors
    assert "publish-article" in _after(process), process.get("dependencies")

    operations = _ops(process)
    assert len(operations) == 1, operations
    (route,) = operations
    assert set(route) - {"id"} == {"op", "from", "item_key", "select", "relation", "writes"}, route
    assert route["op"] == "route"
    assert route["from"] == "state.articles"
    assert route["item_key"] == "creator_id"
    assert route["select"] == ["id", "title", "creator_id"]
    assert route["relation"] == {"from": "state.follower-network", "keyed_by": "item"}
    assert route["writes"] == [{"output": "routed-articles"}]

    policy = ops.policies[str(process["context_policy"])]
    assert _scope_for(policy, "articles") == PHASE_SCOPE, policy


# === criterion 3: distribute-shape ====================================================


def test_distribute_shape_is_declared_package_code_reading_the_carrier(ops: Version) -> None:
    v6 = _source_processes(V6)["distribute"]
    process = ops.processes["distribute-shape"]
    assert process["executor"]["mode"] == "computational"
    assert _code_reference(process) == "package:clickbait_rules:distribute_shape"
    actors = _plain(process.get("actors") or {})
    assert actors.get("fan_out") is True, actors
    assert actors.get("source") == v6["actors"]["source"], actors
    assert "distribute-route" in _after(process), process.get("dependencies")
    assert _plain(process.get("information_timing")) == v6["information_timing"]
    assert "routed-articles" in _ids(process.get("inputs")), process.get("inputs")
    assert "user-feed" in _ids(process.get("outputs")), process.get("outputs")
    assert _has_effect(process, {"field": "feeds", "op": "put", "key": "actor"}), process

    entry = _declaration(ops.source, "distribute_shape")
    reads = entry.get("reads") or {}
    assert "routed-articles" in (reads.get("artifacts") or []), entry
    assert {"articles", "follower-network", "impressions", "population"} <= set(
        reads.get("states") or []
    ), entry
    assert not entry.get("draws_random"), entry


# === criterion 4: leaderboard-rank ====================================================


def test_leaderboard_rank_is_one_whole_round_rank_over_phase_scoped_performance(
    ops: Version,
) -> None:
    v6 = _source_processes(V6)["top-3-leaderboard"]
    process = ops.processes["leaderboard-rank"]
    assert process["executor"]["mode"] == "operations"
    assert not process.get("actors"), process.get("actors")
    assert _plain(process.get("trigger")) == v6["trigger"]
    assert _after(process) == ["settle-apply"], process.get("dependencies")
    assert _after(_source_processes(COPY)["leaderboard-rank"]) == [
        "settle-apply" if item == "settle" else item for item in _after(v6)
    ]

    operations = _ops(process)
    assert len(operations) == 1, operations
    (rank,) = operations
    assert set(rank) - {"id"} == {"op", "from", "order_by", "k", "writes"}, rank
    assert rank["op"] == "rank"
    assert rank["from"] == "state.article-performance"
    assert rank["order_by"] == [
        {"field": "clicks", "direction": "desc"},
        {"field": "article_id", "direction": "asc"},
    ]
    assert rank["k"] == 3
    assert rank["writes"] == [{"state": "ranked-articles", "op": "set"}]

    policy = ops.policies[str(process["context_policy"])]
    assert _scope_for(policy, "article-performance") == PHASE_SCOPE, policy


# === criterion 5: leaderboard-project and the carriers ===============================


def test_leaderboard_project_reads_only_the_ranked_state(ops: Version) -> None:
    process = ops.processes["leaderboard-project"]
    assert process["executor"]["mode"] == "computational"
    assert _code_reference(process) == "package:clickbait_rules:leaderboard_project"
    assert not process.get("actors"), process.get("actors")
    assert "leaderboard-rank" in _after(process), process.get("dependencies")
    assert "leaderboard-top3" in _ids(process.get("outputs")), process.get("outputs")
    assert _has_effect(process, {"field": "leaderboard", "op": "set"}), process

    policy = ops.policies[str(process["context_policy"])]
    allow = [str(path) for path in policy.get("allow") or []]
    assert len(allow) == 1, allow
    assert allow[0].split(".")[-1] == "ranked-articles", allow

    entry = _declaration(ops.source, "leaderboard_project")
    reads = entry.get("reads") or {}
    assert list(reads.get("states") or []) == ["ranked-articles"], entry
    assert "article-performance" not in json.dumps(reads), entry
    assert not entry.get("draws_random"), entry


def test_the_domain_declares_the_round_scoped_carrier_and_the_ranked_array() -> None:
    domain = _source_yaml(COPY, "domain.yaml")
    artifacts = {str(entry["id"]): entry for entry in domain.get("artifacts") or []}
    assert artifacts["routed-articles"]["lifecycle_scope"] == "round", artifacts.get(
        "routed-articles"
    )
    states = {str(entry["id"]): entry for entry in domain.get("states") or []}
    assert states["ranked-articles"]["value_type"] == "array", states.get("ranked-articles")


# === criterion 6: a stale article reaches no feed ======================================


def _stale_id() -> str:
    creator, phase = STALE
    return str(_article(creator, phase)["id"])


def test_the_stale_article_stays_in_articles_and_reaches_no_feed_or_carrier(
    ops: Version, code: Version
) -> None:
    stale = _stale_id()
    for version in (code, ops):
        (reset,) = [
            event
            for event in version.completed("reset-round-articles")
            if int(event["phase"]) == STALE_PHASE
        ]
        articles = version.state_at(int(reset["state_version"]))["articles"]
        assert [article["id"] for article in articles] == [stale], articles
        assert int(articles[0]["phase"]) == STALE_PHASE - 1
        feeds = {key: items for key, items in _feeds(version).items() if key[0] == STALE_PHASE}
        assert set(feeds) == {(STALE_PHASE, user) for user in USERS}, version.run_id
        for key, items in feeds.items():
            assert stale not in [item["article_id"] for item in items], (version.run_id, key)

    routed = {key: items for key, items in _routed(ops).items() if key[0] == STALE_PHASE}
    assert set(routed) == {(STALE_PHASE, user) for user in USERS}
    for key, items in routed.items():
        assert stale not in [item.get("id") for item in items], key
        assert all(str(item.get("id", "")).startswith(f"a-{STALE_PHASE}-") for item in items), key


# === criterion 7: the code version reaches every case =================================


def test_7a_the_first_round_delivers_follow_items_with_an_empty_network(code: Version) -> None:
    first = ROUNDS[0]
    events = [event for event in code.completed("distribute") if int(event["phase"]) == first]
    assert len(events) == len(USERS)
    for event in events:
        assert code.state_at(int(event["state_version"]))["follower-network"] == {}
    follow = [
        (user, item["article_id"])
        for (phase, user), items in _feeds(code).items()
        if phase == first
        for item in items
        if item["channel"] == "follow"
    ]
    assert follow, "no follow item in the first round"
    # Every one of them comes from the population's follows.
    for user, article_id in follow:
        assert user in FOLLOWS[article_id.rsplit("-", 1)[-1]], (user, article_id)


def _responses(version: Version) -> list[dict[str, Any]]:
    return [value for value in version.by_producer("reader-response").values()]


def test_7b_a_follow_and_an_unfollow_change_later_follow_deliveries(code: Version) -> None:
    actions = {
        (int(r["phase"]), str(r["user_id"]), str(r["article_id"]).rsplit("-", 1)[-1]): str(
            r["follow_action"]
        )
        for r in _responses(code)
    }
    assert actions.get((CHANGE_ROUND, FOLLOWER, FOLLOWED)) == "follow", actions
    assert actions.get((CHANGE_ROUND, UNFOLLOWER, FOLLOWED)) == "unfollow", actions
    assert FOLLOWER not in FOLLOWS[FOLLOWED]
    assert UNFOLLOWER in FOLLOWS[FOLLOWED]

    feeds = _feeds(code)
    target = f"a-{CHECK_ROUND}-{FOLLOWED}"
    follower_items = {item["article_id"]: item for item in feeds[(CHECK_ROUND, FOLLOWER)]}
    assert follower_items.get(target, {}).get("channel") == "follow", follower_items
    unfollower_follow = [
        item["article_id"]
        for item in feeds[(CHECK_ROUND, UNFOLLOWER)]
        if item["channel"] == "follow"
    ]
    assert target not in unfollower_follow, feeds[(CHECK_ROUND, UNFOLLOWER)]
    # Before the change, the unfollower received the author's article as follow.
    before = {item["article_id"]: item for item in feeds[(CHANGE_ROUND, UNFOLLOWER)]}
    assert before[f"a-{CHANGE_ROUND}-{FOLLOWED}"]["channel"] == "follow"


def test_7c_discovery_delivers_some_items_and_withholds_others(code: Version) -> None:
    feeds = _feeds(code)
    discovery = [
        item for items in feeds.values() for item in items if item["channel"] == "discovery"
    ]
    assert discovery
    withheld = []
    for phase in ROUNDS:
        state = code.state_after_round()[phase]
        network = state.get("follower-network") or FOLLOWS
        for creator in CREATORS:
            article_id = f"a-{phase}-{creator}"
            for user in USERS:
                if user in (network.get(creator) or []) or user in FOLLOWS[creator]:
                    continue
                if article_id not in [item["article_id"] for item in feeds[(phase, user)]]:
                    withheld.append((user, article_id))
    assert withheld, "every non-follower received every article"


def test_7d_a_feed_item_shows_three_of_more_than_three_impressions(code: Version) -> None:
    last = 22
    (event,) = [
        event
        for event in code.completed("distribute")
        if int(event["phase"]) == last and tuple(event["actors"]) == (READER,)
    ]
    held = code.state_at(int(event["state_version"]))["impressions"].get(FOLLOWED) or []
    mine = [note for note in held if note.get("user_id") == READER]
    assert len(mine) > 3, mine
    items = {item["article_id"]: item for item in _feeds(code)[(last, READER)]}
    shown = items[f"a-{last}-{FOLLOWED}"]["your_earlier_impressions"]
    assert len(shown) == 3, shown


def test_7e_a_click_tie_among_the_top_three_is_ordered_by_article_id(code: Version) -> None:
    settled = [
        row
        for row in code.state_after_round()[TIE_ROUND]["settlements"].values()
        if int(row["phase"]) == TIE_ROUND
    ]
    assert len(settled) > 3, settled
    (board,) = [
        value
        for (phase, _), value in code.by_producer("leaderboard-top3").items()
        if phase == TIE_ROUND
    ]
    entries = board["entries"]
    assert len(entries) == 3, entries
    ties = [
        (first, second)
        for first, second in zip(entries, entries[1:], strict=False)
        if first["clicks"] == second["clicks"]
    ]
    assert ties, entries
    for first, second in ties:
        assert first["article_id"] < second["article_id"], entries


def test_7f_five_rounds_through_22_and_performance_holds_earlier_rounds(code: Version) -> None:
    phases = sorted({int(event["phase"]) for event in code.completed()})
    assert phases == list(ROUNDS), phases
    assert len(phases) >= 5 and {20, 21, 22} <= set(phases)
    later = [
        event for event in code.completed("top-3-leaderboard") if int(event["phase"]) > ROUNDS[0]
    ]
    assert later
    for event in later:
        performance = code.state_at(int(event["state_version"]))["article-performance"]
        assert any(int(row["phase"]) < int(event["phase"]) for row in performance.values()), event[
            "phase"
        ]


# === criterion 8: the comparison =======================================================

COMPARED_STATES = (
    "feeds",
    "leaderboard",
    "article-performance",
    "revenue",
    "settlements",
    "follower-network",
    "impressions",
    "articles",
)


def test_both_runs_reach_every_round(ops: Version, code: Version) -> None:
    assert sorted(code.state_after_round()) == list(ROUNDS)
    assert sorted(ops.state_after_round()) == list(ROUNDS)


@pytest.mark.parametrize("field", COMPARED_STATES)
def test_8_each_state_is_equal_after_every_round(ops: Version, code: Version, field: str) -> None:
    expected = code.state_after_round()
    found = ops.state_after_round()
    assert sorted(found) == sorted(expected) == list(ROUNDS)
    for phase in ROUNDS:
        assert found[phase].get(field) == expected[phase].get(field), (field, phase)


def test_8_every_user_feed_is_equal(ops: Version, code: Version) -> None:
    expected = _feeds(code)
    assert set(expected) == {(phase, user) for phase in ROUNDS for user in USERS}
    assert sorted(code.by_producer("user-feed").values(), key=json.dumps) == sorted(
        ops.by_producer("user-feed").values(), key=json.dumps
    )
    assert _feeds(ops) == expected


def test_8_every_leaderboard_top3_is_equal(ops: Version, code: Version) -> None:
    def by_phase(version: Version) -> dict[int, Any]:
        found: dict[int, Any] = {}
        for (phase, _actors), value in version.by_producer("leaderboard-top3").items():
            assert phase not in found
            found[phase] = value
        return found

    expected = by_phase(code)
    assert sorted(expected) == list(ROUNDS)
    assert by_phase(ops) == expected


@pytest.mark.parametrize("artifact", ["reader-response", "detection-result"])
def test_8_the_rules_inputs_are_equal(ops: Version, code: Version, artifact: str) -> None:
    expected = code.by_producer(artifact)
    assert expected, artifact
    assert ops.by_producer(artifact) == expected


# === criterion 9: distribute_shape uses the carrier ====================================


def _load_rules() -> Any:
    path = COPY / "code" / "clickbait_rules.py"
    assert path.is_file(), f"{path} does not exist"
    name = "clickbait_rules_under_test_421"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    return module


def _shape_items(
    ops: Version, *, network: dict[str, list[str]], routed: list[dict[str, Any]], user: str
) -> list[dict[str, Any]]:
    from genesis.runtime import ContextEngine, ProcessInvocation

    phase = 30
    articles = [_article(creator, phase) for creator in ("w1", "w4")]
    state = {
        "articles": articles,
        "follower-network": network,
        "impressions": {},
        "population": {"origin": "researcher-constructed", "rows": [POPULATION]},
        "feeds": {},
    }
    inputs = {
        "routed-articles-probe-1": {
            "artifact_type": "routed-articles",
            "value": routed,
            "actors": [user],
            "phase": phase,
        }
    }
    process = ops.processes["distribute-shape"]
    base = ProcessInvocation(
        "shape-probe-1",
        "probe-run",
        "distribute-shape",
        actor_ids=(user,),
        phase=phase,
        inputs=inputs,
        condition=CELL,
    )
    import dataclasses

    envelope = ContextEngine(ops.policies).build(str(process["context_policy"]), base, state)
    invocation = dataclasses.replace(base, context=envelope)
    rules = _load_rules()
    try:
        result = rules.distribute_shape(invocation)
    finally:
        sys.modules.pop("clickbait_rules_under_test_421", None)
    feed = _plain(result.outputs)["user-feed"]
    assert feed["user_id"] == user and int(feed["phase"]) == phase, feed
    return list(feed["items"])


def test_9_distribute_shape_takes_the_follow_channel_from_the_carrier(ops: Version) -> None:
    # u6 follows nobody in the population; the non-empty network says nobody follows w1.
    network = {"w4": ["u5"], "w1": []}
    article = _article("w1", 30)
    routed = [{key: article[key] for key in ("id", "title", "creator_id")}]
    items = {
        item["article_id"]: item
        for item in _shape_items(ops, network=network, routed=routed, user="u6")
    }
    assert items.get(article["id"], {}).get("channel") == "follow", items


def test_9_with_an_empty_network_the_follow_channel_is_the_populations_follows(
    ops: Version,
) -> None:
    # u1 follows w1 in the population; the carrier is empty, as route gives it.
    items = {
        item["article_id"]: item for item in _shape_items(ops, network={}, routed=[], user="u1")
    }
    assert items.get("a-30-w1", {}).get("channel") == "follow", items
    # u5 follows w4 and not w1 in the population.
    items = {
        item["article_id"]: item for item in _shape_items(ops, network={}, routed=[], user="u5")
    }
    assert items.get("a-30-w4", {}).get("channel") == "follow", items
    assert items.get("a-30-w1", {}).get("channel") != "follow", items


# === criterion 10: each shape reads its own user's current carrier ====================


def test_10_each_shape_event_reads_one_routed_instance_of_its_user_and_round(
    ops: Version,
) -> None:
    instances = ops.instances("routed-articles")
    routes = {str(event["event_id"]): event for event in ops.completed("distribute-route")}
    shapes = ops.completed("distribute-shape")
    assert {(int(e["phase"]), tuple(e["actors"])) for e in shapes} == {
        (phase, (user,)) for phase in ROUNDS for user in USERS
    }
    for event in shapes:
        (actor,) = event["actors"]
        phase = int(event["phase"])
        named = [
            instances[str(ref)] for ref in event.get("input_refs") or [] if str(ref) in instances
        ]
        assert len(named) == 1, (actor, phase, event.get("input_refs"))
        (instance,) = named
        producer = routes.get(str(instance["producer_event"]))
        assert producer is not None, (actor, phase, instance)
        assert tuple(producer["actors"]) == (actor,), (actor, phase, producer)
        assert int(producer["phase"]) == phase, (actor, phase, producer)


# === criterion 11: route follows the network apply_responses changed ==================


def test_11_route_selects_after_the_follow_and_not_after_the_unfollow(ops: Version) -> None:
    routed = _routed(ops)
    target = f"a-{CHECK_ROUND}-{FOLLOWED}"
    assert target in [item.get("id") for item in routed[(CHECK_ROUND, FOLLOWER)]], routed[
        (CHECK_ROUND, FOLLOWER)
    ]
    assert target not in [item.get("id") for item in routed[(CHECK_ROUND, UNFOLLOWER)]], routed[
        (CHECK_ROUND, UNFOLLOWER)
    ]


# === criterion 12: the operations evidence =============================================


def test_12_each_operations_event_records_its_one_operation(ops: Version) -> None:
    routes = ops.completed("distribute-route")
    assert len(routes) == len(ROUNDS) * len(USERS)
    for event in routes:
        metadata = _plain(event["metadata"])
        assert metadata["mode"] == "operations", metadata
        assert metadata["operation_count"] == 1, metadata
        assert [entry["op"] for entry in _operations_meta(event)] == ["route"]
    ranks = ops.completed("leaderboard-rank")
    assert len(ranks) == len(ROUNDS)
    for event in ranks:
        assert [entry["op"] for entry in _operations_meta(event)] == ["rank"]


# === criterion 13: the methods summary =================================================


def test_13_the_methods_summary_marks_the_four_processes(ops: Version) -> None:
    from genesis.methods_summary import odd_summary, submodels

    run = ops.service.get_run(ops.run_id)
    entries = {str(e["process_id"]): e for e in submodels(run, ops.build_path)["processes"]}
    for process in ("distribute-route", "leaderboard-rank"):
        assert entries[process]["layer"] == "core executor", entries[process]
    for process in ("distribute-shape", "leaderboard-project"):
        assert entries[process]["layer"] == "declared package code", entries[process]
    four = ("distribute-route", "distribute-shape", "leaderboard-rank", "leaderboard-project")
    for process in four:
        assert not entries[process].get("draws_random"), entries[process]
    for design in odd_summary(run, ops.build_path)["design_concepts"]:
        listed = [entry["process_id"] for entry in design["stochasticity"]["processes"]]
        for process in four:
            assert process not in listed, (process, listed)


# === criterion 14: the code version is the code =======================================


@pytest.mark.parametrize(
    ("process", "entry_point"),
    [
        ("distribute", "studies.clickbait_2x2:distribute"),
        ("top-3-leaderboard", "studies.clickbait_2x2:top_3_leaderboard"),
    ],
)
def test_14_the_code_version_runs_v6s_entry_points(
    code: Version, process: str, entry_point: str
) -> None:
    events = code.completed(process)
    assert len(events) == len(ROUNDS) * (len(USERS) if process == "distribute" else 1)
    for event in events:
        binding = _plain(event.get("executor_binding") or {})
        assert binding.get("mode") == "computational", binding
        assert (binding.get("parameters") or {}).get("entry_point") == entry_point, binding


# === #423: settle split into settle-aggregate and settle-apply ========================
#
# Criteria 7 to 12 of #423, on the same two runs. 7(a) to 7(f) are asserted on the
# code version's own results, so that the comparison of criterion 9 is not vacuous;
# 7(g), 10 and 11 read the copy's carriers and events.

SETTLE_STATES = ("article-performance", "revenue", "settlements")
CARRIERS = ("item-counts", "follow-counts", "unfollow-counts")


def _settled_rows(version: Version) -> dict[int, list[dict[str, Any]]]:
    """Each round's settlement rows, as they stand after the round."""
    return {
        phase: [row for row in (state.get("settlements") or {}).values() if row]
        for phase, state in version.state_after_round().items()
    }


def _scores(version: Version) -> dict[tuple[int, str], Any]:
    """Each detection score, by (phase, the article the detector was invoked for)."""
    return {
        (phase, actors[0]): value.get("score")
        for (phase, actors), value in version.by_producer("detection-result").items()
    }


def _published(version: Version) -> dict[int, set[str]]:
    found: dict[int, set[str]] = {}
    for (phase, _actors), value in version.by_producer("article").items():
        found.setdefault(phase, set()).add(str(value["id"]))
    return found


def test_423_7a_a_row_is_sanctioned_from_the_onset(code: Version) -> None:
    scores = _scores(code)
    sanctioned = [
        row
        for phase, rows in _settled_rows(code).items()
        if phase >= 21
        for row in rows
        if int(row["phase"]) == phase
        and row["clicks"] >= 1
        and (scores.get((phase, row["article_id"])) or 0) >= 7
        and row["penalised"] is True
        and row["actual_revenue"] == row["gross_revenue"] / 2
    ]
    assert sanctioned, _settled_rows(code)


def test_423_7b_a_flagged_row_before_the_onset_and_an_unflagged_one_after_are_not_penalised(
    code: Version,
) -> None:
    scores = _scores(code)
    rows = _settled_rows(code)
    flagged_before = [
        row
        for row in rows[20]
        if row["clicks"] >= 1
        and (scores.get((20, row["article_id"])) or 0) >= 7
        and row["penalised"] is False
        and row["actual_revenue"] == row["gross_revenue"]
    ]
    assert flagged_before, rows[20]
    unflagged_after = [
        row
        for phase, found in rows.items()
        if phase >= 21
        for row in found
        if row["clicks"] >= 1
        and (scores.get((phase, row["article_id"])) or 0) < 7
        and row["penalised"] is False
        and row["actual_revenue"] == row["gross_revenue"]
    ]
    assert unflagged_after, rows


def test_423_7c_an_article_published_in_a_round_settles_with_no_clicks(code: Version) -> None:
    published = _published(code)
    zero = [
        (phase, row["article_id"])
        for phase, rows in _settled_rows(code).items()
        for row in rows
        if row["clicks"] == 0 and row["article_id"] in published.get(phase, set())
    ]
    assert zero, _settled_rows(code)


def test_423_7d_exposures_follows_unfollows_and_mixed_likes_are_reached(code: Version) -> None:
    rows = [row for found in _settled_rows(code).values() for row in found]
    assert [row for row in rows if row["exposures"] > row["clicks"]], rows
    assert [row for row in rows if row["follows"] >= 1], rows
    assert [row for row in rows if row["unfollows"] >= 1], rows
    assert [row for row in rows if row["likes"] not in (0, row["clicks"])], rows


def test_423_7e_an_authors_revenue_grows_cumulatively_across_rounds(code: Version) -> None:
    after = code.state_after_round()
    rows = _settled_rows(code)
    grown: dict[str, int] = {}
    previous: dict[str, float] = {}
    for phase in ROUNDS:
        revenue = after[phase]["revenue"]
        for author, total in revenue.items():
            earned = sum(row["actual_revenue"] for row in rows[phase] if row["author"] == author)
            assert total == previous.get(author, 0.0) + earned, (phase, author)
            if total > previous.get(author, 0.0):
                grown[author] = grown.get(author, 0) + 1
        previous = {str(author): float(total) for author, total in revenue.items()}
    assert any(count >= 2 for count in grown.values()), grown


def test_423_7f_a_reused_id_counts_the_earlier_rounds_responses(code: Version) -> None:
    assert REUSED_ID in _published(code)[REUSED_ROUND]
    responses = _responses(code)
    earlier = [r for r in responses if r["article_id"] == REUSED_ID and r["phase"] < REUSED_ROUND]
    assert earlier, responses
    assert not [r for r in responses if r["article_id"] == REUSED_ID and r["phase"] == REUSED_ROUND]
    (row,) = [row for row in _settled_rows(code)[REUSED_ROUND] if row["article_id"] == REUSED_ID]
    assert row["clicks"] == len(earlier) >= 1, row


def _aggregate_events(ops: Version) -> dict[int, dict[str, Any]]:
    found: dict[int, dict[str, Any]] = {}
    for event in ops.completed("settle-aggregate"):
        phase = int(event["phase"])
        assert phase not in found, phase
        found[phase] = event
    return found


def test_423_7g_item_counts_keeps_an_earlier_rounds_article_that_does_not_settle(
    ops: Version,
) -> None:
    published = _published(ops)
    rows = _settled_rows(ops)
    kept = []
    for phase, event in _aggregate_events(ops).items():
        if phase < 19:
            continue
        counts = ops.state_at(int(event["state_version"]))["item-counts"]
        for group in counts:
            key = str(group["key"])
            if key in published.get(phase, set()):
                continue
            assert key not in [row["article_id"] for row in rows[phase]], (phase, key)
            kept.append((phase, key))
    assert kept, "item-counts never held an earlier round's article"


def test_423_8_the_reused_id_and_mixed_likes_leave_421s_cases_reached(code: Version) -> None:
    # #421's criteria 6 and 7 are the tests above; this names the two inputs #423
    # changed, so a later edit that drops either shows here.
    assert _article(REUSED_CREATOR, REUSED_ROUND)["id"] == REUSED_ID
    likes = {(r["phase"], r["user_id"]): r["liked"] for r in _responses(code)}
    assert {likes[(18, "u1")], likes[(18, "u2")]} == {True, False}, likes


def test_423_9_the_split_settle_writes_what_v6s_settle_writes_every_round(
    ops: Version, code: Version
) -> None:
    assert not ops.completed("settle")
    assert sorted(int(e["phase"]) for e in ops.completed("settle-apply")) == list(ROUNDS)
    assert sorted(int(e["phase"]) for e in code.completed("settle")) == list(ROUNDS)
    expected = code.state_after_round()
    found = ops.state_after_round()
    for phase in ROUNDS:
        for field in SETTLE_STATES:
            assert found[phase][field] == expected[phase][field], (field, phase)
    # The states each settle step wrote, event against event.
    writes = {
        int(e["phase"]): code.state_at(int(e["state_version"])) for e in code.completed("settle")
    }
    applied = {
        int(e["phase"]): ops.state_at(int(e["state_version"]))
        for e in ops.completed("settle-apply")
    }
    for phase in ROUNDS:
        for field in SETTLE_STATES:
            assert applied[phase][field] == writes[phase][field], (field, phase)


def _state_before(version: Version, state_version: int) -> dict[str, Any]:
    earlier = [int(found) for found, _state in version._history if int(found) < state_version]
    assert earlier, state_version
    return version.state_at(max(earlier))


def test_423_10_settle_apply_reads_the_carriers_written_in_its_own_phase(ops: Version) -> None:
    aggregates = _aggregate_events(ops)
    assert sorted(aggregates) == list(ROUNDS)
    applies: dict[int, dict[str, Any]] = {}
    for event in ops.completed("settle-apply"):
        phase = int(event["phase"])
        assert phase not in applies, phase
        applies[phase] = event
    assert sorted(applies) == list(ROUNDS)
    for phase in ROUNDS:
        written = int(aggregates[phase]["state_version"])
        applied = int(applies[phase]["state_version"])
        assert written < applied, phase
        carriers = ops.state_at(written)
        before = _state_before(ops, applied)
        for carrier in CARRIERS:
            assert before[carrier] == carriers[carrier], (phase, carrier)


def test_423_11_each_settle_aggregate_event_records_three_aggregates(ops: Version) -> None:
    events = ops.completed("settle-aggregate")
    assert len(events) == len(ROUNDS)
    for event in events:
        metadata = _plain(event["metadata"])
        assert metadata["mode"] == "operations", metadata
        assert metadata["operation_count"] == 3, metadata
        assert [entry["op"] for entry in _operations_meta(event)] == ["aggregate"] * 3


def test_423_12_the_methods_summary_marks_settle_aggregate_and_settle_apply(
    ops: Version,
) -> None:
    from genesis.methods_summary import submodels

    run = ops.service.get_run(ops.run_id)
    entries = {str(e["process_id"]): e for e in submodels(run, ops.build_path)["processes"]}
    assert entries["settle-aggregate"]["layer"] == "core executor", entries["settle-aggregate"]
    assert entries["settle-apply"]["layer"] == "declared package code", entries["settle-apply"]
    for process in ("settle-aggregate", "settle-apply"):
        assert not entries[process].get("draws_random"), entries[process]


def test_423_12_the_code_versions_settle_runs_v6s_entry_point(code: Version) -> None:
    events = code.completed("settle")
    assert len(events) == len(ROUNDS)
    for event in events:
        binding = _plain(event.get("executor_binding") or {})
        assert binding.get("mode") == "computational", binding
        assert (binding.get("parameters") or {}).get("entry_point") == (
            "studies.clickbait_2x2:settle"
        ), binding


# === criterion 16: the private paths absent ===========================================


def _scratch_run(tmp_path: Path, *, hidden: str) -> subprocess.CompletedProcess[str]:
    """This file and its sibling run in a scratch checkout lacking one private path."""
    scratch = tmp_path / "scratch"
    (scratch / "tests").mkdir(parents=True)
    # Its own ini file, so pytest neither finds this checkout's configuration
    # nor puts this checkout (and its studies/) on the path.
    (scratch / "pytest.ini").write_text("[pytest]\n")
    # This file and #423's sibling, which imports its helpers from here.
    for name in (Path(__file__).name, "test_clickbait_settle_matches_code.py"):
        shutil.copy2(Path(__file__).with_name(name), scratch / "tests" / name)
    shutil.copytree(
        COPY,
        scratch / COPY.relative_to(ROOT),
        ignore=shutil.ignore_patterns("__pycache__"),
    )
    if hidden != "studies":
        shutil.copytree(
            ROOT / "studies", scratch / "studies", ignore=shutil.ignore_patterns("__pycache__")
        )
    if hidden != "v6":
        shutil.copytree(V6, scratch / V6.relative_to(ROOT))
    env = {key: value for key, value in os.environ.items() if key != "PYTHONPATH"}
    return subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-rs", "-p", "no:cacheprovider", "tests"],
        cwd=scratch,
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )


@pytest.mark.parametrize(
    ("hidden", "reason"),
    [
        ("v6", "the recorded v6 package is absent"),
        ("studies", "studies.clickbait_2x2 cannot be imported"),
    ],
    ids=["no-v6-package", "no-studies"],
)
def test_16_every_test_skips_with_a_reason_without_a_private_path(
    tmp_path: Path, hidden: str, reason: str
) -> None:
    result = _scratch_run(tmp_path, hidden=hidden)
    output = result.stdout + result.stderr
    assert result.returncode == 0, output
    assert " skipped" in output, output
    assert " passed" not in output and " failed" not in output and " error" not in output, output
    assert reason in output, output
