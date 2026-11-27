"""Compile warnings reach the researcher, and one more mistake is warned about.

Warnings were written to the build's ``validation_report.json`` and nowhere
else: ``compile_study`` did not return them and the UI never showed them. That
is how a reflection meant for every third round ran once, in round 3, with a
warning on file that nobody saw.

A process that reads every instance of an artifact written once per actor, but
answers each invocation with one record naming one of them, silently drops its
reactions to the rest: one reaction for several opened articles. Nothing
warned about it.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from genesis.app import create_app
from genesis.compiler import _advise_reads_many_writes_one
from genesis.service import GenesisService
from genesis.specification.models import OpennessSpec
from tests.test_dataset_export import STUDY

UI = Path(__file__).parents[1] / "src/genesis/static/ui.html"


def _approved(tmp_path: Path) -> GenesisService:
    service = GenesisService(tmp_path)
    draft = service.create_specification(STUDY)
    service.approve_specification("tables", draft["version"], "researcher")
    return service


def test_compile_returns_the_warnings_its_build_records(tmp_path: Path) -> None:
    service = _approved(tmp_path)
    try:
        build = service.compile_study(None, "builds/tables", specification_id="tables")
        report = json.loads((Path(build["path"]) / "validation_report.json").read_text())
        assert report["warnings"], "the fixture compiles with a warning"
        assert build["warnings"] == report["warnings"]
    finally:
        service.close()


def test_the_compile_route_returns_them_too(tmp_path: Path) -> None:
    service = _approved(tmp_path)
    try:
        client = TestClient(create_app(service=service), base_url="http://127.0.0.1")
        response = client.post(
            "/compile", json={"specification_id": "tables", "output": "builds/tables"}
        )
        assert response.status_code == 200, response.text
        assert [item["code"] for item in response.json()["warnings"]] == ["STATE_NEVER_WRITTEN"]
    finally:
        service.close()


HARNESS = r"""
const fs = require('fs'), vm = require('vm'), assert = require('assert/strict');
const elements = new Map();
function element() {
  return {style:{}, children:[], textContent:'', value:'', disabled:false, dataset:{},
    classList:{toggle(){},remove(){},add(){},contains(){return false;}},
    appendChild(child){this.children.push(child);}, get options(){return this.children;},
    set innerHTML(value){this.children=[];}, get innerHTML(){return '';}};
}
global.document = {
  getElementById(id){if(!elements.has(id)) elements.set(id, element()); return elements.get(id);},
  createElement(){return element();}, querySelectorAll(){return [];},
};
global.location = {hash:''};
global.confirm = () => true;
const html = fs.readFileSync(process.argv[2], 'utf8');
vm.runInThisContext(html.match(/<script>([\s\S]*?)<\/script>/)[1]);
let warnings = [{code:'TRIGGER_ROUNDS_WITHOUT_REPEAT', severity:'warning',
                 path:'openness.processes.reflect.trigger',
                 message:'the trigger lists rounds [3, 6, 9] but does not declare repeat: true'}];
request = async (url) => {
  if (url === '/compile') return {path:'builds/s', build_hash:'h', warnings};
  return {};
};
(async () => {
  await compileStudy();
  const shown = document.getElementById('compile-warnings').textContent;
  assert.match(shown, /1 compile warning/);
  assert.match(shown, /TRIGGER_ROUNDS_WITHOUT_REPEAT/);
  assert.match(shown, /openness\.processes\.reflect\.trigger/);
  assert.match(shown, /does not declare repeat: true/);
  warnings = [];
  await compileStudy();
  assert.equal(document.getElementById('compile-warnings').textContent, '',
               'a clean build clears what an earlier one showed');
  console.log('ok');
})().catch(error => { console.error(error); process.exit(1); });
"""


def test_the_ui_shows_each_compile_warning() -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is required for UI handler tests")
    result = subprocess.run(
        [node, "-", str(UI)], input=HARNESS, capture_output=True, text=True, timeout=60
    )
    assert result.returncode == 0, result.stderr or result.stdout
    assert "ok" in result.stdout


def _schema(root: Path, name: str, properties: dict[str, Any]) -> None:
    (root / "schemas").mkdir(exist_ok=True)
    (root / "schemas" / f"{name}.json").write_text(
        json.dumps({"type": "object", "additionalProperties": False, "properties": properties})
    )


def _openness(respond: dict[str, Any]) -> OpennessSpec:
    users = {"source": "population.rows.0.users", "id_field": "id", "fan_out": True}
    creators = {"source": "population.rows.0.creators", "id_field": "id", "fan_out": True}
    processes = [
        {
            "id": "publish-article",
            "executor": {"mode": "deterministic"},
            "context_policy": "none",
            "actors": creators,
            "outputs": [{"artifact_type": "article", "schema_ref": "article-schema"}],
        },
        {
            "id": "respond-to-read",
            "executor": {"mode": "deterministic"},
            "context_policy": "none",
            "actors": users,
            "inputs": ["article"],
            "outputs": [{"artifact_type": "reader-response", "schema_ref": "response-schema"}],
            **respond,
        },
    ]
    return OpennessSpec.model_validate(
        {"schema_version": "1.0", "study_id": "s", "processes": processes}
    )


def test_reading_every_article_but_answering_one_is_warned_about(tmp_path: Path) -> None:
    _schema(tmp_path, "article-schema", {"title": {"type": "string"}})
    _schema(tmp_path, "response-schema", {"article_id": {"type": "string"}, "liked": {}})
    [warning] = _advise_reads_many_writes_one(_openness({}), tmp_path)
    assert warning["code"] == "READS_MANY_WRITES_ONE"
    assert warning["severity"] == "warning"
    assert warning["path"] == "openness.processes.respond-to-read.outputs"
    for named in ("respond-to-read", "article", "publish-article", "article_id"):
        assert named in warning["message"]


def test_one_turn_per_article_is_not_warned_about(tmp_path: Path) -> None:
    _schema(tmp_path, "article-schema", {"title": {"type": "string"}})
    _schema(tmp_path, "response-schema", {"article_id": {"type": "string"}, "liked": {}})
    per = {
        "actors": {
            "source": "population.rows.0.users",
            "id_field": "id",
            "fan_out": True,
            "per": {"source": "clicks.${actor}.opened", "id_field": "article_id"},
        }
    }
    assert _advise_reads_many_writes_one(_openness(per), tmp_path) == []


def test_an_answer_that_names_no_single_article_is_not_warned_about(tmp_path: Path) -> None:
    _schema(tmp_path, "article-schema", {"title": {"type": "string"}})
    # One record about the whole round -- a summary, not a per-article reaction.
    _schema(tmp_path, "response-schema", {"summary": {"type": "string"}})
    assert _advise_reads_many_writes_one(_openness({}), tmp_path) == []
    # A list of reactions answers every article it was shown.
    _schema(
        tmp_path,
        "response-schema",
        {"reactions": {"type": "array", "items": {"type": "object"}}, "article_id": {}},
    )
    assert _advise_reads_many_writes_one(_openness({}), tmp_path) == []


def test_an_id_the_engine_writes_per_actor_is_not_warned_about(tmp_path: Path) -> None:
    # Each actor is the article it answers about (a detector over articles): the
    # engine writes article_id itself, so every instance gets its own record.
    _schema(tmp_path, "article-schema", {"title": {"type": "string"}})
    _schema(tmp_path, "response-schema", {"article_id": {"type": "string"}, "liked": {}})
    output = {
        "artifact_type": "reader-response",
        "schema_ref": "response-schema",
        "actor_fields": ["article_id"],
    }
    assert _advise_reads_many_writes_one(_openness({"outputs": [output]}), tmp_path) == []
