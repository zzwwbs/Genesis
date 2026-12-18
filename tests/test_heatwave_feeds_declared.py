"""Heatwave's two feeds, declared with the admitted operations and run offline (Issue #419).

The study package ``tests/fixtures/heatwave_feeds/`` declares the per-actor
follow feed as one ``route`` (process ``follow-feed``) and the followed-plus-top-3
feed as ``route``, ``aggregate`` and ``rank`` in the operations process
``feed-parts``, followed by the package-code union ``feed-union``. The model
process ``browse`` reads each user's ``home-feed`` and returns a ``reaction``
that replaces the user's entry in the ``reposts`` state.

The entry points are the ones the Issue names: ``GenesisService.compile_study``,
``create_run`` / ``execute_run`` with no ``executor_overrides``,
``replay_run(source, mode=ReplayMode.FULL)``, the run's events, artifacts and
state history, ``executor_code_reference`` of ``genesis.execution_manifest``, and
``genesis.methods_summary.submodels`` / ``odd_summary``.

Model replies come from ``ScriptedProvider``, which replaces
``genesis.service.OpenAICompatibleProvider``. It reads the user and the round
from the rendered prompt (the package renders ``{actor_ids}`` and ``{phase}``):
every JSON value in the prompt is skipped, then a labelled ``user``/``actor`` or
``round``/``phase`` token is taken if there is one, and otherwise the single
bare user id and the single bare round number left in the text.

Every expected value below is written out from the tables in the Issue. None is
computed with the operations. Every ``genesis`` name is imported inside the code
that uses it, so the file collects on the base, where the package does not exist.
"""

from __future__ import annotations

import json
import re
import shutil
import sys
import threading
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "tests" / "fixtures" / "heatwave_feeds"
BUILD = "builds/heatwave-feeds"
SOURCE_RUN = "heatwave-source"
KEY_ENV = "GENESIS_HEATWAVE_TEST_KEY"

USERS = ("u1", "u2", "u3", "u4", "u5")
PHASES = (0, 1, 2)
FOLLOWS = {"u1": ["u2"], "u2": ["u1", "u3"], "u3": [], "u4": ["u3", "u5"], "u5": ["u1"]}
AUTHORS = {"p1": "u1", "p2": "u2", "p3": "u3", "p4": "u4", "p5": "u5", "p6": "u2"}


def _post(post_id: str) -> dict[str, str]:
    author = AUTHORS[post_id]
    return {"id": post_id, "author": author, "text": f"post {post_id} by {author}"}


def _posts(*ids: str) -> list[dict[str, str]]:
    return [_post(post_id) for post_id in ids]


# The scripted `reaction` of `browse`, by round and user.
REPLIES: dict[int, dict[str, dict[str, str]]] = {
    0: {
        "u1": {"post_id": "p6", "action": "repost"},
        "u2": {"post_id": "p6", "action": "repost"},
        "u3": {"post_id": "p1", "action": "repost"},
        "u4": {"post_id": "p2", "action": "repost"},
        "u5": {"post_id": "p1", "action": "repost"},
    },
    1: {
        "u1": {"post_id": "p2", "action": "skip"},
        "u2": {"post_id": "p1", "action": "skip"},
        "u3": {"post_id": "p1", "action": "skip"},
        "u4": {"post_id": "p3", "action": "skip"},
        "u5": {"post_id": "p1", "action": "skip"},
    },
    2: {user: {"post_id": "p1", "action": "repost"} for user in USERS},
}

EXPECTED_TOP3: dict[int, list[dict[str, Any]]] = {
    0: [{"key": "p4", "reposts": 2}, {"key": "p3", "reposts": 1}, {"key": "p5", "reposts": 1}],
    1: [{"key": "p1", "reposts": 2}, {"key": "p6", "reposts": 2}, {"key": "p2", "reposts": 1}],
    2: [],
}

EXPECTED_FOLLOW_FEED: dict[str, list[dict[str, str]]] = {
    "u1": _posts("p2", "p6"),
    "u2": _posts("p1", "p3"),
    "u3": [],
    "u4": _posts("p3", "p5"),
    "u5": _posts("p1"),
}

EXPECTED_HOME_FEED: dict[str, dict[int, list[dict[str, str]]]] = {
    "u1": {
        0: _posts("p2", "p6", "p4", "p3", "p5"),
        1: _posts("p2", "p6", "p1"),
        2: _posts("p2", "p6"),
    },
    "u2": {
        0: _posts("p1", "p3", "p4", "p5"),
        1: _posts("p1", "p3", "p6", "p2"),
        2: _posts("p1", "p3"),
    },
    "u3": {0: _posts("p4", "p3", "p5"), 1: _posts("p1", "p6", "p2"), 2: []},
    "u4": {
        0: _posts("p3", "p5", "p4"),
        1: _posts("p3", "p5", "p1", "p6", "p2"),
        2: _posts("p3", "p5"),
    },
    "u5": {0: _posts("p1", "p4", "p3", "p5"), 1: _posts("p1", "p6", "p2"), 2: _posts("p1")},
}

FOLLOW_RELATION = {
    "from": "state.users",
    "keyed_by": "actor",
    "id_field": "id",
    "list_field": "follows",
}


# --- the scripted provider -----------------------------------------------------------


_USER = re.compile(r"\bu\d+\b")
_NUMBER = re.compile(r"(?<![\w.])\d+(?![\w.])")
_LABELLED_USER = re.compile(r"\b(?:user|actor)s?\b\W{0,4}(u\d+)\b", re.IGNORECASE)
_LABELLED_ROUND = re.compile(r"\b(?:round|phase)\b\W{0,4}(\d+)\b", re.IGNORECASE)


def _without_json(text: str) -> str:
    """The text with every JSON object, array and string it holds removed."""
    decoder = json.JSONDecoder()
    kept: list[str] = []
    index = 0
    while index < len(text):
        char = text[index]
        if char in '{["':
            try:
                _value, end = decoder.raw_decode(text, index)
            except ValueError:
                pass
            else:
                kept.append(" ")
                index = end
                continue
        kept.append(char)
        index += 1
    return "".join(kept)


def _one(found: set[str], what: str, text: str) -> str:
    if len(found) != 1:
        raise AssertionError(
            f"the prompt does not name exactly one {what}: {sorted(found)}\n{text}"
        )
    return next(iter(found))


def read_request(text: str) -> tuple[str, int]:
    """The (user, round) a rendered prompt asks about."""
    plain = _without_json(text)
    users = set(_LABELLED_USER.findall(plain)) or set(_USER.findall(plain))
    rounds = set(_LABELLED_ROUND.findall(plain)) or {
        found for found in _NUMBER.findall(plain) if int(found) in PHASES
    }
    return _one(users, "user", text), int(_one(rounds, "round", text))


class ScriptedProvider:
    """Answers each `browse` call from the reply table. Opens no connection."""

    provider = "openai-compatible"
    calls: list[tuple[str, int]] = []
    _lock = threading.Lock()

    def __init__(self, **kwargs: Any) -> None:
        self.model = str(kwargs.get("model"))

    @classmethod
    def reset(cls) -> None:
        with cls._lock:
            cls.calls = []

    def generate(self, request: Any) -> Any:
        from genesis.providers import ProviderResponse

        text = request.prompt if request.system is None else f"{request.system}\n{request.prompt}"
        user, phase = read_request(text)
        with type(self)._lock:
            type(self).calls.append((user, phase))
        value = dict(REPLIES[phase][user])
        return ProviderResponse(
            json.dumps(value), self.provider, request.model, "scripted", parsed=value
        )


# --- the workspace ---------------------------------------------------------------------


def _thaw(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _thaw(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [_thaw(item) for item in value]
    return value


def _ids(entries: Any) -> list[str]:
    """The artifact ids a process's ``inputs`` or ``outputs`` list names."""
    found: list[str] = []
    for entry in entries or []:
        if isinstance(entry, str):
            found.append(entry)
        elif isinstance(entry, Mapping):
            found.append(str(entry.get("artifact_type") or entry.get("id")))
    return found


class Heatwave:
    """The compiled package and its one offline source run."""

    def __init__(self, root: Path) -> None:
        from genesis.service import GenesisService

        assert PACKAGE.is_dir(), f"the study package {PACKAGE} does not exist"
        workspace = root / "ws"
        workspace.mkdir()
        self.source = workspace / "heatwave_feeds"
        shutil.copytree(PACKAGE, self.source)
        self.service = GenesisService(workspace)
        self.build = self.service.compile_study(self.source, BUILD)
        self.build_path = Path(self.build["path"])
        self.study_id = str(self.build["study_id"])
        self.processes = {
            str(process["id"]): process
            for process in json.loads((self.build_path / "processes.json").read_text())
        }
        self.source_calls: list[tuple[str, int]] = []
        self._register_profiles()

    def _register_profiles(self) -> None:
        compiled = json.loads((self.build_path / "model_profiles.json").read_text())
        used = {
            str(process["executor"].get("model_profile"))
            for process in self.processes.values()
            if process["executor"].get("mode") in {"generative", "semantic-evaluator"}
        }
        for profile in compiled:
            if profile["id"] not in used:
                continue
            endpoint = str(profile.get("endpoint_ref") or "")
            self.service.create_model_profile(
                {
                    "id": profile["id"],
                    "provider": "openai-compatible",
                    "base_url": endpoint if "://" in endpoint else "https://example.test/v1",
                    "model": profile["model"],
                    "api_key_env": KEY_ENV,
                }
            )

    def run(self, run_id: str) -> dict[str, Any]:
        self.service.create_run(
            {"id": run_id, "study_id": self.study_id, "build": self.build["path"]}
        )
        return self.service.execute_run(run_id)

    def events(self, run_id: str) -> list[dict[str, Any]]:
        return self.service.persistence.list_events(run_id)

    def completed(self, run_id: str, process: str) -> list[dict[str, Any]]:
        return [
            event
            for event in self.events(run_id)
            if event.get("kind") == "process_completed" and event.get("process_id") == process
        ]

    def instances(self, run_id: str) -> dict[str, dict[str, Any]]:
        """Every stored artifact instance of the run, by instance id."""
        found: dict[str, dict[str, Any]] = {}
        for row in self.service.persistence.list_artifacts(run_id):
            payload = json.loads(row["payload"])
            if isinstance(payload, dict) and "declared_artifact_id" in payload:
                found[str(row["artifact_id"])] = payload
        return found

    def output_of(self, run_id: str, event: Mapping[str, Any], artifact: str) -> Any:
        found = [
            payload
            for payload in self.instances(run_id).values()
            if payload.get("declared_artifact_id") == artifact
            and payload.get("producer_event") == event["event_id"]
        ]
        assert len(found) == 1, (event["event_id"], artifact, found)
        return _thaw(found[0]["value"])

    def by_user_and_phase(
        self, run_id: str, process: str, artifact: str
    ) -> dict[tuple[str, int], Any]:
        """The ``artifact`` each ``process`` event wrote, keyed by (user, phase)."""
        values: dict[tuple[str, int], Any] = {}
        for event in self.completed(run_id, process):
            (actor,) = event["actors"]
            key = (str(actor), int(event["phase"]))
            assert key not in values, f"{process} ran twice for {key}"
            values[key] = self.output_of(run_id, event, artifact)
        return values

    def state(self, run_id: str) -> dict[str, Any]:
        history = self.service.persistence.list_state_history(run_id)
        return _thaw(history[-1][1]) if history else {}

    def close(self) -> None:
        self.service.close()


@pytest.fixture(scope="module")
def heatwave(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Heatwave]:
    before = set(sys.modules)
    patch = pytest.MonkeyPatch()
    opened: Heatwave | None = None
    try:
        patch.setenv("GENESIS_INTENT_CHECK", "0")
        patch.setenv(KEY_ENV, "not-a-real-key")
        patch.setattr("genesis.service.OpenAICompatibleProvider", ScriptedProvider)
        ScriptedProvider.reset()
        opened = Heatwave(tmp_path_factory.mktemp("heatwave"))
        result = opened.run(SOURCE_RUN)
        assert result["status"] == "completed", result
        opened.source_calls = list(ScriptedProvider.calls)
        yield opened
    finally:
        if opened is not None:
            opened.close()
        patch.undo()
        # The package's code is loaded as package code; unload it afterwards.
        for name in set(sys.modules) - before:
            if name.startswith(("genesis_package_", "genesis_outside_")) or name == "feeds":
                sys.modules.pop(name, None)


def _operations(event: Mapping[str, Any]) -> list[dict[str, Any]]:
    metadata = _thaw(event.get("metadata") or {})
    assert "operations" in metadata, f"the event records no operations list: {metadata}"
    operations = metadata["operations"]
    assert isinstance(operations, list), metadata
    return operations


def _trace(events: list[dict[str, Any]]) -> list[tuple[Any, ...]]:
    return [
        (event.get("phase"), tuple(event.get("actors") or ()), _operations(event))
        for event in events
    ]


def _every_user_and_phase() -> set[tuple[str, int]]:
    return {(user, phase) for user in USERS for phase in PHASES}


def _ops(process: Mapping[str, Any]) -> list[dict[str, Any]]:
    executor = process["executor"]
    return _thaw((executor.get("parameters") or {}).get("operations") or [])


def _writes(operation: Mapping[str, Any]) -> list[dict[str, Any]]:
    return sorted(_thaw(operation.get("writes") or []), key=lambda w: json.dumps(w, sort_keys=True))


# === criterion 1: the package compiles and its processes are ordered ===============


def test_the_package_compiles_with_four_processes_over_rounds_0_to_2(heatwave: Heatwave) -> None:
    protocol = json.loads((heatwave.build_path / "protocol.json").read_text())
    time_model = protocol["time_model"]
    assert (time_model["start"], time_model["end"]) == (0, 2), time_model

    modes = {pid: process["executor"]["mode"] for pid, process in heatwave.processes.items()}
    assert modes == {
        "follow-feed": "operations",
        "feed-parts": "operations",
        "feed-union": "computational",
        "browse": "generative",
    }, modes
    assert "feed-parts" in (heatwave.processes["feed-union"].get("dependencies") or {}).get(
        "after", []
    )
    assert "feed-union" in (heatwave.processes["browse"].get("dependencies") or {}).get("after", [])

    # In the run, each user's feed-parts, feed-union and browse commit in that order.
    order: dict[tuple[str, str, int], int] = {}
    for process in ("feed-parts", "feed-union", "browse"):
        for event in heatwave.completed(SOURCE_RUN, process):
            (actor,) = event["actors"]
            order[(process, str(actor), int(event["phase"]))] = int(event["commit_order"])
    for user, phase in _every_user_and_phase():
        assert (
            order[("feed-parts", user, phase)]
            < order[("feed-union", user, phase)]
            < order[("browse", user, phase)]
        ), (user, phase)


# === criterion 2: the follow feed is one route =====================================


def test_the_follow_feed_is_one_route_fanned_out_per_user(heatwave: Heatwave) -> None:
    operations = _ops(heatwave.processes["follow-feed"])
    assert len(operations) == 1, operations
    (route,) = operations
    assert route["op"] == "route"
    assert route["from"] == "state.posts"
    assert route["item_key"] == "author"
    assert route["relation"] == FOLLOW_RELATION
    assert _writes(route) == _writes(
        {
            "writes": [
                {"output": "followed-posts"},
                {"state": "follow-feeds", "op": "put", "key": "actor"},
            ]
        }
    )

    actors = sorted(
        (int(event["phase"]), tuple(event["actors"]))
        for event in heatwave.completed(SOURCE_RUN, "follow-feed")
    )
    assert actors == sorted((phase, (user,)) for user in USERS for phase in PHASES), actors


# === criterion 3: feed-parts is route, aggregate, rank =============================


def test_feed_parts_is_route_then_filtered_aggregate_then_top_3_rank(heatwave: Heatwave) -> None:
    operations = _ops(heatwave.processes["feed-parts"])
    assert [operation["op"] for operation in operations] == ["route", "aggregate", "rank"]
    route, aggregate, rank = operations

    assert route["from"] == "state.posts"
    assert route["item_key"] == "author"
    assert route["relation"] == FOLLOW_RELATION
    assert _thaw(route.get("writes")) == [{"output": "followed-items"}]

    assert aggregate["from"] == "state.reposts"
    assert aggregate["where"] == {"path": "record.action", "op": "eq", "value": "repost"}
    assert aggregate["group_by"] == "post_id"
    assert aggregate["aggregates"] == [{"name": "reposts", "op": "count"}]
    assert not aggregate.get("writes"), aggregate

    assert aggregate.get("id"), "the aggregate needs an id for the rank to read"
    assert rank["from"] == f"result:{aggregate['id']}"
    assert rank["order_by"] == [
        {"field": "reposts", "direction": "desc"},
        {"field": "key", "direction": "asc"},
    ]
    assert rank["k"] == 3
    assert _thaw(rank.get("writes")) == [{"output": "top-repost-items"}]

    actors = sorted(
        (int(event["phase"]), tuple(event["actors"]))
        for event in heatwave.completed(SOURCE_RUN, "feed-parts")
    )
    assert actors == sorted((phase, (user,)) for user in USERS for phase in PHASES), actors


# === criterion 4: the union is declared package code ===============================


def test_feed_union_is_declared_package_code(heatwave: Heatwave) -> None:
    process = heatwave.processes["feed-union"]
    assert process["executor"]["mode"] == "computational"
    from genesis.execution_manifest import executor_code_reference

    reference = str(executor_code_reference(process))
    match = re.fullmatch(r"package:feeds:([A-Za-z_][A-Za-z0-9_]*)", reference)
    assert match, reference
    function = match.group(1)

    assert set(_ids(process.get("inputs"))) >= {"followed-items", "top-repost-items"}, process
    assert "home-feed" in _ids(process.get("outputs")), process

    declarations = yaml.safe_load((heatwave.source / "code" / "declarations.yaml").read_text())
    entries = [
        entry
        for entry in declarations["functions"]
        if entry.get("module") == "feeds" and entry.get("function") == function
    ]
    assert len(entries) == 1, declarations
    (entry,) = entries
    reads = entry.get("reads") or {}
    assert set(reads.get("artifacts") or []) >= {"followed-items", "top-repost-items"}, entry
    assert "posts" in (reads.get("states") or []), entry
    assert not entry.get("draws_random"), entry


# === criterion 5: round-scoped carriers and the browse effect ======================


def test_the_carriers_are_round_scoped_and_browse_replaces_the_users_repost(
    heatwave: Heatwave,
) -> None:
    catalog = {
        str(entry["id"]): entry
        for entry in json.loads((heatwave.build_path / "artifact_catalog.json").read_text())
    }
    for artifact in ("followed-items", "top-repost-items", "home-feed"):
        assert catalog[artifact]["lifecycle_scope"] == "round", catalog.get(artifact)

    browse = heatwave.processes["browse"]
    assert "home-feed" in _ids(browse.get("inputs")), browse
    assert "reaction" in _ids(browse.get("outputs")), browse
    assert {"field": "reposts", "op": "put", "key": "actor", "from": "reaction"} in _thaw(
        browse.get("state_effects") or []
    ), browse


# === criterion 6: the follow feed, run offline =====================================


def test_every_follow_feed_is_the_posts_of_the_followed_accounts(heatwave: Heatwave) -> None:
    followed = heatwave.by_user_and_phase(SOURCE_RUN, "follow-feed", "followed-posts")
    assert set(followed) == _every_user_and_phase()
    for (user, phase), value in followed.items():
        assert value == EXPECTED_FOLLOW_FEED[user], (user, phase, value)
    assert heatwave.state(SOURCE_RUN)["follow-feeds"] == EXPECTED_FOLLOW_FEED


# === criterion 7: the top 3 and the empty carriers =================================


def test_every_user_gets_the_rounds_top_3_and_u3_gets_empty_carriers(heatwave: Heatwave) -> None:
    top = heatwave.by_user_and_phase(SOURCE_RUN, "feed-parts", "top-repost-items")
    followed = heatwave.by_user_and_phase(SOURCE_RUN, "feed-parts", "followed-items")
    assert set(top) == _every_user_and_phase()
    assert set(followed) == _every_user_and_phase()
    for (user, phase), value in top.items():
        assert value == EXPECTED_TOP3[phase], (user, phase, value)
    for (user, phase), value in followed.items():
        assert value == EXPECTED_FOLLOW_FEED[user], (user, phase, value)
    for phase in PHASES:
        assert followed[("u3", phase)] == []
    assert top[("u3", 2)] == []


# === criterion 8: the home feed ====================================================


def test_every_home_feed_is_followed_posts_then_the_new_top_3(heatwave: Heatwave) -> None:
    home = heatwave.by_user_and_phase(SOURCE_RUN, "feed-union", "home-feed")
    assert set(home) == _every_user_and_phase()
    for (user, phase), value in home.items():
        assert value == EXPECTED_HOME_FEED[user][phase], (user, phase, value)
        ids = [post["id"] for post in value]
        assert len(ids) == len(set(ids)), (user, phase, ids)


# === criterion 9: the count is filtered and global =================================


def test_a_skip_does_not_count_toward_the_top_3(heatwave: Heatwave) -> None:
    top = heatwave.by_user_and_phase(SOURCE_RUN, "feed-parts", "top-repost-items")
    for user in USERS:
        keys = [record["key"] for record in top[(user, 0)]]
        assert "p2" not in keys, (user, keys)


def test_the_top_3_counts_every_users_reposts(heatwave: Heatwave) -> None:
    top = heatwave.by_user_and_phase(SOURCE_RUN, "feed-parts", "top-repost-items")
    assert {"key": "p4", "reposts": 2} in top[("u3", 0)], top[("u3", 0)]
    home = heatwave.by_user_and_phase(SOURCE_RUN, "feed-union", "home-feed")
    assert _post("p4") in home[("u3", 0)], home[("u3", 0)]


# === criterion 10: the union reads the acting user's current carriers ==============


def test_feed_union_reads_one_current_carrier_of_each_kind_from_its_users_parts(
    heatwave: Heatwave,
) -> None:
    instances = heatwave.instances(SOURCE_RUN)
    parts = {event["event_id"]: event for event in heatwave.completed(SOURCE_RUN, "feed-parts")}
    unions = heatwave.completed(SOURCE_RUN, "feed-union")
    assert {(e["actors"][0], int(e["phase"])) for e in unions} == _every_user_and_phase()
    for event in unions:
        (actor,) = event["actors"]
        phase = int(event["phase"])
        refs = [str(ref) for ref in event.get("input_refs") or []]
        for carrier in ("followed-items", "top-repost-items"):
            named = [
                instances[ref]
                for ref in refs
                if ref in instances and instances[ref].get("declared_artifact_id") == carrier
            ]
            assert len(named) == 1, (actor, phase, carrier, refs)
            (instance,) = named
            assert instance["phase"] == phase, (actor, phase, carrier, instance)
            producer = parts.get(instance["producer_event"])
            assert producer is not None, (actor, phase, carrier, instance)
            assert tuple(producer["actors"]) == (actor,), (actor, phase, carrier, producer)
            assert int(producer["phase"]) == phase, (actor, phase, carrier, producer)


# === criterion 11: the scripted calls and the reposts state ========================


def test_the_provider_answers_each_user_once_per_round(heatwave: Heatwave) -> None:
    calls = heatwave.source_calls
    assert len(calls) == 15, calls
    assert sorted(calls) == sorted(_every_user_and_phase()), calls
    browse = {
        (str(event["actors"][0]), int(event["phase"]))
        for event in heatwave.completed(SOURCE_RUN, "browse")
    }
    assert browse == _every_user_and_phase()
    assert heatwave.state(SOURCE_RUN)["reposts"] == REPLIES[2]


# === criterion 12: the operations evidence =========================================


def test_each_operations_event_records_its_operations(heatwave: Heatwave) -> None:
    parts = heatwave.completed(SOURCE_RUN, "feed-parts")
    assert len(parts) == 15
    for event in parts:
        metadata = _thaw(event["metadata"])
        assert metadata["mode"] == "operations", metadata
        assert metadata["operation_count"] == 3, metadata
        assert [entry["op"] for entry in _operations(event)] == ["route", "aggregate", "rank"]

    follow = heatwave.completed(SOURCE_RUN, "follow-feed")
    assert len(follow) == 15
    for event in follow:
        metadata = _thaw(event["metadata"])
        assert metadata["mode"] == "operations", metadata
        assert metadata["operation_count"] == 1, metadata
        assert [entry["op"] for entry in _operations(event)] == ["route"]


# === criterion 13: a full replay matches, offline ==================================


def test_a_full_replay_matches_without_a_provider_call(heatwave: Heatwave) -> None:
    from genesis.replay import ReplayMode

    calls_before = len(ScriptedProvider.calls)
    replay = heatwave.service.replay_run(SOURCE_RUN, mode=ReplayMode.FULL)
    assert len(ScriptedProvider.calls) == calls_before, ScriptedProvider.calls[calls_before:]

    child = str(replay["run_id"])
    assert heatwave.service.get_run(child)["status"] == "completed"
    result = replay["lineage"]["replay_result"]
    assert result["status"] == "matched", result
    assert result["differences"] == [], result
    assert "events" in result["surfaces_compared"], result
    assert "state" in result["surfaces_compared"], result

    for process in ("follow-feed", "feed-parts"):
        source_trace = _trace(heatwave.completed(SOURCE_RUN, process))
        assert len(source_trace) == 15
        assert _trace(heatwave.completed(child, process)) == source_trace, process
    assert heatwave.by_user_and_phase(
        child, "feed-union", "home-feed"
    ) == heatwave.by_user_and_phase(SOURCE_RUN, "feed-union", "home-feed")


# === criterion 14: the methods summary and the code identity =======================


def test_the_methods_summary_marks_core_executors_and_declared_union(heatwave: Heatwave) -> None:
    from genesis.methods_summary import odd_summary, submodels

    run = heatwave.service.get_run(SOURCE_RUN)
    entries = {str(e["process_id"]): e for e in submodels(run, heatwave.build_path)["processes"]}
    assert entries["follow-feed"]["layer"] == "core executor", entries["follow-feed"]
    assert entries["feed-parts"]["layer"] == "core executor", entries["feed-parts"]
    assert entries["feed-union"]["layer"] == "declared package code", entries["feed-union"]

    for design in odd_summary(run, heatwave.build_path)["design_concepts"]:
        listed = [entry["process_id"] for entry in design["stochasticity"]["processes"]]
        for process in ("follow-feed", "feed-parts", "feed-union"):
            assert process not in listed, (process, listed)

    manifest = run["manifest"]
    for key in ("executor_code", "code_labels"):
        value = manifest.get(key) or {}
        assert isinstance(value, Mapping), (key, value)
        assert "follow-feed" not in value, (key, value)
        assert "feed-parts" not in value, (key, value)
        assert "feed-union" in value, (key, value)
