"""The Run tab shows the durability mode the serving process writes under.

Issue #94 (milestone ``provider-robustness``, slice
``portal-workspace-durability``): ``GET /system/durability`` reports the mode
``GenesisService.__init__`` fixed when it opened the workspace, and the Run tab
shows that value or says it could not be read. It never reads the settings file
or assumes durable, and never runs ``doctor()``'s object scan.

The API tests drive ``create_app(service=...)`` with FastAPI's ``TestClient``.
The page tests use the Node ``vm`` harness of ``tests/test_run_control_ui.py``
with ``request`` stubbed, so no provider is called.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from genesis.app import create_app
from genesis.service import GenesisService

ROOT = Path(__file__).resolve().parents[1]
UI = ROOT / "src" / "genesis" / "static" / "ui.html"
DOC = ROOT / "docs" / "GENESIS_Architecture.md"

_ABSENT = object()


# ---- helpers --------------------------------------------------------------------


def _write_settings(workspace: Path, content: Any) -> Path:
    """Write ``.genesis/settings.json``; ``_ABSENT`` removes it."""
    path = workspace / ".genesis" / "settings.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    if content is _ABSENT:
        if path.exists():
            path.unlink()
        return path
    path.write_text(json.dumps(content))
    return path


def _open(workspace: Path) -> tuple[GenesisService, TestClient]:
    service = GenesisService(workspace)
    return service, TestClient(create_app(service=service), base_url="http://127.0.0.1")


def _client(workspace: Path, content: Any = _ABSENT) -> tuple[GenesisService, TestClient]:
    _write_settings(workspace, content)
    return _open(workspace)


def _handler_bodies(page: str) -> dict[str, str]:
    """Each top-level function name mapped to its body, by brace matching."""
    bodies: dict[str, str] = {}
    for match in re.finditer(r"(?:async )?function ([a-zA-Z0-9_]+)\s*\([^)]*\)\s*\{", page):
        start = match.end()
        depth, index = 1, start
        while index < len(page) and depth:
            depth += {"{": 1, "}": -1}.get(page[index], 0)
            index += 1
        bodies[match.group(1)] = page[start:index]
    return bodies


# ---- the route ------------------------------------------------------------------


@pytest.mark.parametrize(
    ("content", "expected"),
    [
        (_ABSENT, "durable"),
        ({}, "durable"),
        ({"durability": "durable"}, "durable"),
        ({"durability": "fast"}, "fast"),
    ],
)
def test_the_route_reports_the_mode_the_service_opened_with(
    tmp_path: Path, content: Any, expected: str
) -> None:
    workspace = tmp_path / "workspace"
    service, client = _client(workspace, content)
    response = client.get("/system/durability")
    assert response.status_code == 200
    assert response.json() == {"durability": expected}
    # The guarantee's server half: the route and doctor name the same mode,
    # while the route reads it without doctor's scan.
    assert service.doctor()["checks"]["durability"] == expected


def test_a_settings_edit_does_not_change_an_open_service_s_mode(tmp_path: Path) -> None:
    """The page must show the mode this process writes under, not the file."""
    workspace = tmp_path / "workspace"
    service, client = _client(workspace, _ABSENT)
    assert client.get("/system/durability").json() == {"durability": "durable"}

    _write_settings(workspace, {"durability": "fast"})
    assert client.get("/system/durability").json() == {"durability": "durable"}

    reopened, reopened_client = _open(workspace)
    assert reopened.persistence.durability == "fast"
    assert reopened_client.get("/system/durability").json() == {"durability": "fast"}


def test_the_route_neither_calls_doctor_nor_hashes_an_object(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    workspace = tmp_path / "workspace"
    _, client = _client(workspace, {"durability": "fast"})

    def fail(*_: Any, **__: Any) -> Any:
        raise AssertionError("the durability route must not run doctor()'s scan")

    monkeypatch.setattr(GenesisService, "doctor", fail)
    monkeypatch.setattr("genesis.service.hashlib.sha256", fail)

    response = client.get("/system/durability")
    assert response.status_code == 200
    assert response.json() == {"durability": "fast"}


def test_the_route_is_a_read_only_system_route() -> None:
    paths = create_app().openapi()["paths"]
    assert "/system/durability" in paths
    operation = paths["/system/durability"]
    assert set(operation) == {"get"}
    assert operation["get"]["tags"] == ["system"]


@pytest.mark.skipif(not DOC.is_file(), reason="docs/GENESIS_Architecture.md is local-only")
def test_the_architecture_states_the_counts_the_app_serves() -> None:
    """§7's numbers drifted to 58 and 47 while the app served 69 and 57."""
    from fastapi.routing import APIRoute

    documentation_routes = {"/openapi.json", "/docs", "/docs/oauth2-redirect", "/redoc"}
    app = create_app()
    operations = {
        (method, route.path)
        for route in app.routes
        if isinstance(route, APIRoute) and route.path not in documentation_routes
        for method in route.methods
    }
    openapi_paths = app.openapi()["paths"]

    text = DOC.read_text(encoding="utf-8")
    heading = re.search(r"### HTTP \((\d+) application operations; (\d+) OpenAPI paths\)", text)
    assert heading, "§7 must state both counts in its HTTP heading"
    assert int(heading.group(1)) == len(operations)
    assert int(heading.group(2)) == len(openapi_paths)


# ---- the page -------------------------------------------------------------------

PRELUDE = r"""
const fs = require('fs'), vm = require('vm'), assert = require('assert/strict');
const elements = new Map();
function element() {
  return {style:{}, children:[], textContent:'', value:'', disabled:false, dataset:{},
    classList:{toggle(){},remove(){},add(){},contains(){return false;}},
    appendChild(child){this.children.push(child);},
    get options(){return this.children;},
    set innerHTML(value){this.children=[];}, get innerHTML(){return '';}};
}
global.document = {
  getElementById(id){if(!elements.has(id)) elements.set(id, element()); return elements.get(id);},
  createElement(){return element();}, querySelectorAll(){return [];},
};
global.location = {hash:''};
global.confirm = () => true;
const html = fs.readFileSync(process.argv[2], 'utf8');
const mode = process.argv[3];
const calls = [];
global.__calls = calls;
// Answer the page's own request() at fetch, so its load hook runs as it does
// in the browser and the wrapper's error text is exercised too.
global.fetch = async (url) => {
  calls.push(url);
  let body;
  if (url === '/system/durability') {
    if (mode === 'error') throw new Error('x');
    body = JSON.stringify({durability: mode});
  } else if (url === '/runs') {
    body = '[]';
  } else if (url === '/llm/profiles') {
    body = JSON.stringify({items: []});
  } else if (url === '/elicitation/workflows/three-layer-study') {
    body = JSON.stringify({stages: []});
  } else {
    throw new Error('unexpected ' + url);
  }
  return {ok:true, status:200, statusText:'OK', headers:{get:() => 'application/json'},
          text: async () => body};
};
vm.runInThisContext(html.match(/<script>([\s\S]*?)<\/script>/)[1]);
"""


def _run_page(mode: str, script: str) -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is required for UI handler tests")
    result = subprocess.run(
        [node, "-", str(UI), mode],
        input=PRELUDE + script,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr or result.stdout
    assert "ok" in result.stdout


@pytest.mark.parametrize("mode", ["durable", "fast"])
def test_the_page_shows_the_mode_the_route_returned(mode: str) -> None:
    _run_page(
        mode,
        f"""
(async () => {{
  await new Promise(resolve => setImmediate(resolve));
  const reads = __calls.filter(url => url === '/system/durability');
  assert.equal(reads.length, 1, 'initTabs must ask for the mode exactly once');
  const shown = document.getElementById('durability-mode').textContent;
  assert.match(shown, /{mode}/);
  console.log('ok');
}})().catch(error => {{ console.error(error); process.exit(1); }});
""",
    )


def test_a_failed_read_is_reported_and_does_not_stop_the_page() -> None:
    _run_page(
        "error",
        """
(async () => {
  await new Promise(resolve => setImmediate(resolve));
  const reads = __calls.filter(url => url === '/system/durability');
  assert.equal(reads.length, 1, 'the page asks once, even when it fails');
  const shown = document.getElementById('durability-mode').textContent;
  assert.match(shown, /could not read/i);
  assert.ok(shown.includes('Network error: /system/durability (x)'), shown);
  assert.doesNotMatch(shown, /\\bdurable\\b/);
  assert.doesNotMatch(shown, /\\bfast\\b/);
  assert.ok(__calls.includes('/runs'), 'refreshRuns still ran after the failure');
  console.log('ok');
})().catch(error => { console.error(error); process.exit(1); });
""",
    )


def test_the_panel_explains_how_to_change_the_mode_and_what_fast_risks() -> None:
    page = UI.read_text()
    assert ".genesis/settings.json" in page
    assert '{"durability": "fast"}' in page
    assert "only while no GENESIS process has the workspace open" in page
    assert "then restart" in page
    assert "operating-system crash or a power loss" in page
    assert "lose committed runs or corrupt the database" in page


def test_the_mode_is_written_into_the_page_from_one_function() -> None:
    page = UI.read_text()
    bodies = _handler_bodies(page)
    writers = [name for name, body in bodies.items() if "'durability-mode'" in body]
    assert writers == ["loadDurability"], writers
    assert "innerHTML" not in bodies["loadDurability"]
    assert "textContent" in bodies["loadDurability"]
    assert "loadDurability()" in bodies["initTabs"]
