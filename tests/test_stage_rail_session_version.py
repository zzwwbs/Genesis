"""The stage rail shows a session the workflow version it recorded (Issue #231).

Review #195 found that ``GET /elicitation/workflows/{workflow_id}`` always served
the latest definition and that the portal built its stage rail and stage titles
from that one object, whatever version the shown session recorded. A session
begun under a kept version would be shown another version's stages as soon as a
version changed them.

The API cases (criteria 1 to 4) use a copy of the two-version fixture
``tests/fixtures/workflow_versions/versioned-study`` whose kept version ``1``
has its stage titles renamed, so the source of a title is observable; the
top-level package is version ``2``.

The portal cases (criteria 5 to 8) run the real handlers of
``src/genesis/static/ui.html`` in Node with a minimal DOM and a stubbed
``fetch``, recording the URLs requested and reading the rail's rendered titles.
The two workflow versions served there differ in their titles and in their stage
lists (version 2 adds a stage), and the page's unversioned request is answered
with version 2, the latest. They are skipped when ``node`` is absent.

Entry points: ``GET /elicitation/workflows/{workflow_id}`` with and without
``?version=``, ``GET /elicitation/workflows``, ``GenesisService.get_elicitation_workflow``
under ``GENESIS_WORKFLOWS``; in the page, ``renderElicitation``,
``resumeElicitation``, ``startElicitation`` and the rail's own buttons. No
provider is called.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "workflow_versions" / "versioned-study"
UI = Path(__file__).resolve().parents[1] / "src" / "genesis" / "static" / "ui.html"
README = Path(__file__).resolve().parents[1] / "README.md"
WORKFLOW_ID = "versioned-study"
CODE = "WORKFLOW_VERSION_UNKNOWN"

V1_TITLES = {
    "foundation": "Groundwork as first kept",
    "framing": "Framing as first kept",
    "closing": "Closing as first kept",
}
V2_TITLES = {"foundation": "Foundation", "framing": "Framing", "closing": "Closing"}


# --- the fixture registry -------------------------------------------------------------


def _retitle(stages: Path, titles: dict[str, str]) -> None:
    for path in stages.glob("*.yaml"):
        text = path.read_text()
        stage_id = re.search(r"^id: (\S+)$", text, re.MULTILINE)
        assert stage_id is not None, path
        new = re.sub(
            r"^title: .*$", f"title: {titles[stage_id.group(1)]}", text, count=1, flags=re.M
        )
        assert new != text, path
        path.write_text(new)


def _two_version_root(tmp_path: Path) -> Path:
    """Versions 1 and 2 of one workflow, top-level 2, version 1's titles renamed."""
    root = tmp_path / "workflows-two"
    shutil.copytree(FIXTURE, root / WORKFLOW_ID)
    _retitle(root / WORKFLOW_ID / "versions" / "1" / "stages", V1_TITLES)
    return root


def _v1_only_root(tmp_path: Path) -> Path:
    """The same version 1, held alone as the top-level package."""
    root = tmp_path / "workflows-one"
    shutil.copytree(FIXTURE / "versions" / "1", root / WORKFLOW_ID)
    _retitle(root / WORKFLOW_ID / "stages", V1_TITLES)
    return root


def _client(root: Path, workspace: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    from fastapi.testclient import TestClient

    from genesis.app import create_app

    monkeypatch.setenv("GENESIS_WORKFLOWS", str(root))
    return TestClient(create_app(workspace), base_url="http://127.0.0.1")


def _files(directory: Path) -> dict[str, bytes]:
    if not directory.exists():
        return {}
    return {
        str(path.relative_to(directory)): path.read_bytes()
        for path in sorted(directory.rglob("*"))
        if path.is_file()
    }


def _key_sets(body: dict[str, Any]) -> tuple[set[str], list[set[str]]]:
    return set(body), [set(stage) for stage in body["stages"]]


# --- Criterion 1: a held version is served by ?version= ------------------------------


def test_the_route_serves_version_one_when_asked_for_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = _client(_two_version_root(tmp_path), tmp_path / "workspace", monkeypatch)
    response = client.get(f"/elicitation/workflows/{WORKFLOW_ID}?version=1")
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["id"] == WORKFLOW_ID
    assert body["version"] == "1"
    assert [(stage["id"], stage["title"]) for stage in body["stages"]] == [
        ("foundation", V1_TITLES["foundation"]),
        ("framing", V1_TITLES["framing"]),
        ("closing", V1_TITLES["closing"]),
    ]


def test_version_one_is_served_exactly_as_its_own_projection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Asked for by version, version 1 is the body it has when it is the only package."""
    alone = _client(_v1_only_root(tmp_path), tmp_path / "workspace-one", monkeypatch)
    expected = alone.get(f"/elicitation/workflows/{WORKFLOW_ID}").json()
    assert expected["version"] == "1"

    client = _client(_two_version_root(tmp_path), tmp_path / "workspace-two", monkeypatch)
    response = client.get(f"/elicitation/workflows/{WORKFLOW_ID}", params={"version": "1"})
    assert response.status_code == 200, response.text
    assert response.json() == expected


def test_the_route_serves_version_two_when_asked_for_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = _client(_two_version_root(tmp_path), tmp_path / "workspace", monkeypatch)
    latest = client.get(f"/elicitation/workflows/{WORKFLOW_ID}").json()
    response = client.get(f"/elicitation/workflows/{WORKFLOW_ID}?version=2")
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["version"] == "2"
    assert [(stage["id"], stage["title"]) for stage in body["stages"]] == list(V2_TITLES.items())
    assert body == latest


# --- Criterion 2: without version, the latest, as before -----------------------------


def test_without_version_the_bundled_workflow_is_its_latest_projection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from fastapi.testclient import TestClient

    from genesis.app import create_app
    from genesis.service import GenesisService

    monkeypatch.delenv("GENESIS_WORKFLOWS", raising=False)
    workspace = tmp_path / "workspace"
    client = TestClient(create_app(workspace), base_url="http://127.0.0.1")
    response = client.get("/elicitation/workflows/three-layer-study")
    assert response.status_code == 200, response.text
    expected = GenesisService(workspace).get_elicitation_workflow("three-layer-study")
    assert response.json() == json.loads(json.dumps(expected))


def test_without_version_the_fixture_registry_serves_its_latest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from genesis.service import GenesisService

    root = _two_version_root(tmp_path)
    workspace = tmp_path / "workspace"
    client = _client(root, workspace, monkeypatch)
    response = client.get(f"/elicitation/workflows/{WORKFLOW_ID}")
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["version"] == "2"
    assert [(stage["id"], stage["title"]) for stage in body["stages"]] == list(V2_TITLES.items())
    expected = GenesisService(workspace).get_elicitation_workflow(WORKFLOW_ID)
    assert body == json.loads(json.dumps(expected))


@pytest.mark.parametrize("version", ["1", "2"])
def test_a_versioned_response_has_the_keys_of_the_unversioned_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, version: str
) -> None:
    client = _client(_two_version_root(tmp_path), tmp_path / "workspace", monkeypatch)
    plain = client.get(f"/elicitation/workflows/{WORKFLOW_ID}").json()
    versioned = client.get(f"/elicitation/workflows/{WORKFLOW_ID}?version={version}")
    assert versioned.status_code == 200, versioned.text
    plain_top, plain_stages = _key_sets(plain)
    top, stages = _key_sets(versioned.json())
    assert top == plain_top
    assert all(keys == plain_stages[0] for keys in stages + plain_stages)


def test_an_unknown_workflow_without_version_is_still_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = _client(_two_version_root(tmp_path), tmp_path / "workspace", monkeypatch)
    response = client.get("/elicitation/workflows/no-such-study")
    assert response.status_code >= 400, response.text


# --- Criterion 3: a version not held is refused by name ------------------------------


def test_a_version_not_held_is_refused_by_name_and_writes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    workspace = tmp_path / "workspace"
    client = _client(_two_version_root(tmp_path), workspace, monkeypatch)
    before = _files(workspace)
    response = client.get(f"/elicitation/workflows/{WORKFLOW_ID}?version=9")
    assert response.status_code == 422, response.text
    error = response.json()["error"]
    assert error["code"] == CODE
    message = error["message"]
    assert WORKFLOW_ID in message
    assert re.search(r"(?<![\w.])9(?![\w.])", message), message
    held = message.split("held", 1)[-1]
    assert re.search(r"(?<![\w.])1(?![\w.])", held), message
    assert re.search(r"(?<![\w.])2(?![\w.])", held), message
    assert _files(workspace) == before


# --- Criterion 4: the listing shows the latest only ----------------------------------


def test_the_listing_still_shows_the_latest_version_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = _client(_two_version_root(tmp_path), tmp_path / "workspace", monkeypatch)
    response = client.get("/elicitation/workflows")
    assert response.status_code == 200, response.text
    body = response.json()
    items = body["items"] if isinstance(body, dict) and "items" in body else body
    assert [(item["id"], item["version"]) for item in items] == [(WORKFLOW_ID, "2")]
    assert [stage["title"] for stage in items[0]["stages"]] == list(V2_TITLES.values())


# --- Criteria 5 to 8: the portal ------------------------------------------------------

# The harness defines a minimal DOM and a fetch stub, loads the page's script, and
# exposes helpers. ``serve(url)`` answers a request; a test replaces it or holds a
# reply with ``hold(url)``, which returns a handle to answer it later.
HARNESS = r"""
const fs = require('fs'), vm = require('vm'), assert = require('assert/strict');
const elements = new Map();
function element(tag) {
  const node = {tagName: tag || 'div', style:{}, children:[], textContent:'', value:'',
    disabled:false, hidden:false, dataset:{}, options:[],
    classList:{toggle(){},remove(){},add(){},contains(){return false;}},
    appendChild(child){this.children.push(child); return child;},
    querySelector(selector){
      for (const child of this.children) {
        if (!child || typeof child !== 'object') continue;
        if ((child.className || '').split(' ').includes(selector.slice(1))) return child;
        const found = child.querySelector && child.querySelector(selector); if (found) return found;
      }
      return null;
    },
    querySelectorAll(){return [];},
    replaceChildren(...nodes){this.children=nodes.filter(n => n && typeof n === 'object');},
    setAttribute(){}, focus(){}, scrollIntoView(){}, addEventListener(){},
    set innerHTML(value){this.children=[];}, get innerHTML(){return '';}};
  return node;
}
global.document = {
  getElementById(id){if(!elements.has(id)) elements.set(id, element()); return elements.get(id);},
  createElement(tag){return element(tag);}, querySelectorAll(){return [];},
  querySelector(selector){return this.getElementById(selector);},
  addEventListener(){}, body: element('body')
};
global.window = global;
global.location = {hash:'', search:'', pathname:'/ui'};
global.history = {replaceState(){}};
global.localStorage = {getItem(){return null;}, setItem(){}, removeItem(){}};
global.confirm = () => true;

const STAGE_V1 = [
  {id:'foundation', title:'Groundwork as first kept', owned_paths:['/study']},
  {id:'framing', title:'Framing as first kept', owned_paths:['/theory']},
  {id:'closing', title:'Closing as first kept', owned_paths:['/outcomes']}];
const STAGE_V2 = [
  {id:'foundation', title:'Foundation', owned_paths:['/study']},
  {id:'framing', title:'Framing', owned_paths:['/theory']},
  {id:'review', title:'Review', owned_paths:['/review']},
  {id:'closing', title:'Closing', owned_paths:['/outcomes']}];
function workflow(id, version) {
  return {id, version, title:'Versioned study', session_persistence:'disk',
    stages:(version === '1' ? STAGE_V1 : STAGE_V2).map(stage => ({...stage,
      opening_question:'?', checklist_items:[], ambiguity_topics:[], depends_on:[],
      completion_rules:[], approval_required:true})),
    invalidation:{}, theory_templates:[]};
}
function session(id, workflowId, version) {
  const ids = version === '1' ? ['foundation', 'framing', 'closing']
                              : ['foundation', 'framing', 'review', 'closing'];
  const stages = {};
  ids.forEach((stageId, index) => {
    stages[stageId] = index === 0 ? {status:'approved', turn_count:2, accepted_revision:1}
      : index === 1 ? {status:'clarifying', turn_count:1} : {status:'not_started'};
  });
  return {session_id:id, specification_id:'study-' + id, workflow_id:workflowId,
    workflow_version:version, model_profile_id:'assistant', researcher_id:'researcher',
    base_specification_version:1, version:1, status:'awaiting_answer',
    current_stage:'framing', current_question:'What frames it?', current_suggestions:[],
    allowed_actions:['submit_message'], stages, turns:[
      {id:1, stage_id:'foundation', question:'Q1', answer:'A1', response_mode:'free_form'},
      {id:2, stage_id:'framing', question:'Q2', answer:'A2', response_mode:'free_form'}],
    clarification:{turns_used:1, max_turns:5, turns_remaining:4, remaining_decisions:[]},
    last_assistant_attempts:[]};
}
const SESSIONS = {
  'old': session('old', 'three-layer-study', '1'),
  'new': session('new', 'three-layer-study', '2'),
  'other': session('other', 'versioned-study', '1'),
};
const requested = [];
const held = new Map();
function refusal(code, message, status) {
  return {status, body:{error:{code, message:`${code}: ${message}`}}};
}
function serve(url, options) {
  const [path, query] = url.split('?');
  const params = new URLSearchParams(query || '');
  let match = path.match(/^\/elicitation\/workflows\/([^/]+)$/);
  if (match) {
    const id = decodeURIComponent(match[1]);
    if (!['three-layer-study', 'versioned-study'].includes(id)) {
      return refusal('NOT_FOUND', 'resource not found', 404);
    }
    if (!params.has('version')) return {status:200, body:workflow(id, '2')};
    const version = params.get('version');
    if (version === '1' || version === '2') return {status:200, body:workflow(id, version)};
    return refusal('WORKFLOW_VERSION_UNKNOWN',
      `workflow '${id}' version '${version}' is not held; held versions: 1, 2`, 422);
  }
  match = path.match(/^\/elicitation\/sessions\/([^/]+)$/);
  const known = match && SESSIONS[decodeURIComponent(match[1])];
  if (known) return {status:200, body:known};
  if (path === '/elicitation/sessions' && options && options.method === 'POST') {
    return {status:200, body:SESSIONS['new']};
  }
  if (path === '/elicitation/sessions') return {status:200, body:{items:[]}};
  if (path === '/llm/profiles') return {status:200, body:{items:[]}};
  if (path === '/runs') return {status:200, body:{items:[]}};
  if (path === '/system/durability') return {status:200, body:{durability:'strict'}};
  return refusal('NOT_FOUND', 'resource not found', 404);
}
function respond(reply) {
  const text = JSON.stringify(reply.body);
  return {ok: reply.status >= 200 && reply.status < 300, status: reply.status,
    statusText: String(reply.status), headers: {get(){return 'application/json';}},
    async text(){return text;}, async json(){return reply.body;}};
}
// A held URL's reply waits until the test answers it.
function hold(url) {
  const handle = {};
  handle.promise = new Promise(resolve => { handle.resolve = resolve; });
  held.set(url, handle);
  return handle;
}
global.fetch = (url, options = {}) => {
  const target = String(url);
  requested.push(target);
  const handle = held.get(target);
  if (handle) {
    held.delete(target);
    return handle.promise.then(reply => respond(reply || serve(target, options)));
  }
  return Promise.resolve(respond(serve(target, options)));
};
async function settle() { for (let i = 0; i < 30; i++) await new Promise(r => setTimeout(r, 0)); }
const workflowRequests = () => requested.filter(url => url.startsWith('/elicitation/workflows/'));
function railTitles() {
  return document.getElementById('elicitation-stage-list').children
    .map(item => {
      const name = item.querySelector('.stage-name');
      return name ? name.textContent : null;
    });
}
function shown() {
  return {rail: railTitles(),
    progress: document.getElementById('elicitation-progress').textContent,
    title: document.getElementById('current-stage-title').textContent,
    summary: document.getElementById('workspace-stage-summary').textContent};
}
function historyTitle() {
  document.getElementById('elicitation-stage-list').children[0].onclick();
  const title = document.getElementById('stage-history-title').textContent;
  // Return to the active stage so the next check starts from it.
  const current = document.getElementById('elicitation-stage-list').children[1];
  if (current) current.onclick();
  return title;
}
const V1_SHOWN = {rail:STAGE_V1.map(s => s.title), progress:'1 / 3',
  title:'Framing as first kept', summary:'Framing as first kept'};
const V2_SHOWN = {rail:STAGE_V2.map(s => s.title), progress:'1 / 4',
  title:'Framing', summary:'Framing'};
// The fallback for a v1 session whose version is not held: its own stage ids.
const OWN_IDS = {rail:['foundation', 'framing', 'closing'], progress:'1 / 3',
  title:'framing', summary:'framing'};

"""

LOAD_PAGE = r"""
const html = fs.readFileSync(process.argv[2], 'utf8');
vm.runInThisContext(html.match(/<script>([\s\S]*?)<\/script>/)[1]);
const page = (name) => vm.runInThisContext(name);
"""


def _program(script: str, before_load: str = "") -> str:
    program = HARNESS + before_load + LOAD_PAGE
    program += "\n(async () => {\nawait settle();\n" + script + "\n})().catch(e => {"
    program += " console.error(e && e.stack ? e.stack : e); process.exit(1); });\n"
    return program


def _run_page(script: str, before_load: str = "") -> str:
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is required for UI handler tests")
    result = subprocess.run(
        [node, "-", str(UI)],
        input=_program(script, before_load),
        text=True,
        capture_output=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    return result.stdout


def test_rendering_a_version_one_session_builds_the_rail_from_version_one() -> None:
    _run_page(
        r"""
const before = workflowRequests().length;
page('renderElicitation')(SESSIONS['old']);
await settle();
assert.ok(workflowRequests().slice(before).includes('/elicitation/workflows/three-layer-study?version=1'),
  'the page must request the version the session recorded: ' + JSON.stringify(requested));
assert.deepEqual(shown(), V1_SHOWN);
assert.equal(historyTitle(), 'Groundwork as first kept');
"""
    )


def test_resuming_a_version_one_session_builds_the_rail_from_version_one() -> None:
    _run_page(
        r"""
await page('resumeElicitation')('old');
await settle();
assert.ok(workflowRequests().includes('/elicitation/workflows/three-layer-study?version=1'),
  JSON.stringify(requested));
assert.deepEqual(shown(), V1_SHOWN);
assert.equal(historyTitle(), 'Groundwork as first kept');
"""
    )


def test_the_workflow_id_requested_is_the_session_s_own() -> None:
    _run_page(
        r"""
await page('resumeElicitation')('other');
await settle();
assert.ok(workflowRequests().includes('/elicitation/workflows/versioned-study?version=1'),
  JSON.stringify(requested));
assert.deepEqual(shown(), V1_SHOWN);
"""
    )


def test_each_shown_session_gets_its_own_version_and_a_held_one_is_not_refetched() -> None:
    _run_page(
        r"""
document.getElementById('elicitation-profile-id').value = 'assistant';
document.getElementById('elicitation-spec-id').value = 'fresh-study';
await page('startElicitation')();
await settle();
assert.deepEqual(shown(), V2_SHOWN, 'a new session records and shows the latest');
let count = workflowRequests().length;
page('renderElicitation')(SESSIONS['new']);
await settle();
assert.equal(workflowRequests().length, count, 'the held version must not be requested again');

await page('resumeElicitation')('old');
await settle();
assert.deepEqual(shown(), V1_SHOWN, 'a version 1 session is shown version 1');
count = workflowRequests().length;
page('renderElicitation')(SESSIONS['old']);
await settle();
assert.equal(workflowRequests().length, count, 'the held version must not be requested again');

await page('resumeElicitation')('new');
await settle();
assert.deepEqual(shown(), V2_SHOWN, 'the latest again is shown the latest');
assert.ok(workflowRequests().some(url =>
  url === '/elicitation/workflows/three-layer-study?version=2'
  || url === '/elicitation/workflows/three-layer-study'), JSON.stringify(requested));
count = workflowRequests().length;
page('renderElicitation')(SESSIONS['new']);
await settle();
assert.equal(workflowRequests().length, count, 'the held version must not be requested again');
"""
    )


def test_while_the_version_is_unanswered_the_rail_uses_the_session_s_own_ids() -> None:
    _run_page(
        r"""
// The latest is held first, so a stale rail would show its titles.
page('renderElicitation')(SESSIONS['new']);
await settle();
assert.deepEqual(shown(), V2_SHOWN);
const pending = hold('/elicitation/workflows/three-layer-study?version=1');
page('renderElicitation')(SESSIONS['old']);
await settle();
assert.ok(requested.includes('/elicitation/workflows/three-layer-study?version=1'),
  JSON.stringify(requested));
assert.deepEqual(shown(), OWN_IDS, 'before the answer, the session\'s own stage ids');
assert.equal(historyTitle(), 'foundation');
pending.resolve();
await settle();
assert.deepEqual(shown(), V1_SHOWN, 'after the answer, version 1');
"""
    )


def test_a_refused_version_leaves_the_rail_on_the_session_s_own_ids() -> None:
    _run_page(
        r"""
page('renderElicitation')(SESSIONS['new']);
await settle();
assert.deepEqual(shown(), V2_SHOWN);
const pending = hold('/elicitation/workflows/three-layer-study?version=1');
page('renderElicitation')(SESSIONS['old']);
await settle();
pending.resolve({status:422, body:{error:{code:'WORKFLOW_VERSION_UNKNOWN',
  message:"WORKFLOW_VERSION_UNKNOWN: workflow 'three-layer-study' version '1' is not held; "
    + 'held versions: 2'}}});
await settle();
assert.deepEqual(shown(), OWN_IDS, 'a refused version falls back to the session\'s own ids');
assert.equal(historyTitle(), 'foundation');
"""
    )


def test_a_reply_for_a_version_no_longer_shown_is_discarded() -> None:
    _run_page(
        r"""
page('renderElicitation')(SESSIONS['new']);
await settle();
const late = hold('/elicitation/workflows/three-layer-study?version=1');
page('renderElicitation')(SESSIONS['old']);
await settle();
assert.ok(requested.includes('/elicitation/workflows/three-layer-study?version=1'),
  JSON.stringify(requested));
page('renderElicitation')(SESSIONS['new']);
await settle();
assert.deepEqual(shown(), V2_SHOWN);
late.resolve();
await settle();
assert.deepEqual(shown(), V2_SHOWN, 'the late version 1 reply must not replace the rail');
page('renderElicitation')(SESSIONS['new']);
await settle();
assert.deepEqual(shown(), V2_SHOWN);
"""
    )


def test_a_late_reply_for_the_latest_does_not_replace_a_kept_version() -> None:
    """Whatever the page asks for the latest at load answers only after a v1 session is shown."""
    _run_page(
        r"""
await page('resumeElicitation')('old');
await settle();
assert.deepEqual(shown(), V1_SHOWN);
lateLatest.resolve(); lateVersioned.resolve();
await settle();
assert.deepEqual(shown(), V1_SHOWN, 'a reply for the latest must not replace version 1');
page('renderElicitation')(SESSIONS['old']);
await settle();
assert.deepEqual(shown(), V1_SHOWN);
""",
        before_load=r"""
const lateLatest = hold('/elicitation/workflows/three-layer-study');
const lateVersioned = hold('/elicitation/workflows/three-layer-study?version=2');
""",
    )


def test_the_url_the_page_requests_is_served_by_the_app(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The versioned URL the page builds answers 200 with that version from the app."""
    stdout = _run_page(
        r"""
const before = workflowRequests().length;
page('renderElicitation')(SESSIONS['other']);
await settle();
console.log(JSON.stringify(workflowRequests().slice(before)));
"""
    )
    urls = json.loads(stdout.strip().splitlines()[-1])
    versioned = [url for url in urls if "?" in url]
    assert versioned, f"the page asked for no version: {urls}"
    client = _client(_two_version_root(tmp_path), tmp_path / "workspace", monkeypatch)
    for url in versioned:
        response = client.get(url)
        assert response.status_code == 200, (url, response.text)
        assert response.json()["version"] == "1"


def test_the_page_still_calls_only_served_routes_and_builds_no_markup_from_the_wire() -> None:
    """Pin: the route-wiring and markup checks of test_ui_wiring hold for this page."""
    from genesis.app import create_app

    page = UI.read_text()
    served = {getattr(route, "path", "") for route in create_app().routes}
    patterns = [
        re.compile("^" + re.sub(r"\\\{[^}]*\\\}", "[^/]+", re.escape(route)) + "/?$")
        for route in served
    ]
    called = set(re.findall(r"request\(`([^`?]+)`", page)) | set(
        re.findall(r"request\('([^'?]+)'", page)
    )
    missing = sorted(
        call
        for call in called
        if not any(pattern.match(re.sub(r"\$\{[^}]*\}", "x", call)) for pattern in patterns)
    )
    assert not missing, missing
    offenders = [
        line.strip()
        for line in page.splitlines()
        if re.search(r"\.innerHTML\s*=", line) and re.search(r"\$\{", line)
    ]
    assert not offenders, offenders


# --- Criteria 9 and 10: documentation -------------------------------------------------


def _kept_versions_paragraph() -> str:
    text = README.read_text()
    paragraphs = [block for block in re.split(r"\n\s*\n", text) if "kept" in block.lower()]
    candidates = [
        block for block in paragraphs if "top-level package" in block or "versions/" in block
    ]
    assert candidates, "the README's kept-versions paragraph is gone"
    return " ".join(" ".join(candidates).split())


def test_the_readme_no_longer_says_the_rail_shows_only_the_latest() -> None:
    text = " ".join(README.read_text().split())
    assert "only one the listing endpoints and the stage rail show" not in text
    paragraph = _kept_versions_paragraph()
    assert "?version=" in paragraph, paragraph
    assert "/elicitation/workflows/" in paragraph, paragraph
    assert CODE in paragraph, paragraph
    assert re.search(r"stage rail|stages of the version", paragraph), paragraph
    assert re.search(r"listing", paragraph), paragraph


def test_the_architecture_route_line_names_the_optional_version() -> None:
    architecture = Path(__file__).resolve().parents[1] / "docs" / "GENESIS_Architecture.md"
    if not architecture.exists():
        pytest.skip("docs/ is private and absent from this checkout")
    lines = [
        line for line in architecture.read_text().splitlines() if "/elicitation/workflows" in line
    ]
    assert lines, "the architecture names no /elicitation/workflows route"
    assert any(re.search(r"\bversion\b", line) for line in lines), lines
