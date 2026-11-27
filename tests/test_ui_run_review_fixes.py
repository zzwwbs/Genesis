"""The Run tab never pays for, or shows, a run the researcher did not just ask for.

From the 2026-11-06 review of the UI:

- A recompile left the protocol plan quoted for the previous build in force, so
  "Execute protocol" could dispatch paid runs against a quote for a different
  study.
- Run reused one fixed run id per study: after the first run completed, every
  later click returned that completed run and showed it as the new result.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

UI = Path(__file__).parents[1] / "src/genesis/static/ui.html"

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
document.getElementById('study-id').value = 'study';
const calls = [];
const created = [];
request = async (url, options = {}) => {
  calls.push({url, body: options.body ? JSON.parse(options.body) : null});
  if (url === '/compile') return {path:'builds/study', build_hash:'h', warnings:[]};
  if (url === '/runs' && options.method === 'POST') {
    const id = JSON.parse(options.body).id;
    if (created.includes(id)) throw new Error('ALREADY_EXISTS: ' + id);
    created.push(id);
    return {id, status:'created'};
  }
  const execute = url.match(/^\/runs\/([^/]+)\/execute$/);
  if (execute) return {id: execute[1], status:'completed'};
  if (url.endsWith('/protocol')) return {status:'planned', runs:2};
  throw new Error('unexpected ' + url);
};
(async () => {
  // A plan quoted before a recompile does not authorise executing after it.
  await planProtocol();
  assert.equal(document.getElementById('protocol-execute').disabled, false);
  await compileStudy();
  assert.equal(document.getElementById('protocol-execute').disabled, true,
               'a recompile withdraws the quote');
  const before = calls.length;
  await executeProtocol();
  const dispatched = calls.slice(before)
    .filter(c => c.url.endsWith('/protocol') && !(c.body || {}).plan);
  assert.equal(dispatched.length, 0, 'nothing is dispatched against the old quote');

  // Each click on Run creates and executes a run of its own.
  await runStudy();
  const first = JSON.parse(document.getElementById('run-output').textContent).id;
  await runStudy();
  const second = JSON.parse(document.getElementById('run-output').textContent).id;
  assert.notEqual(first, second, 'the second click runs, and shows, a new run');
  const executed = calls.filter(c => /\/execute$/.test(c.url)).map(c => c.url);
  assert.deepEqual(executed, [`/runs/${first}/execute`, `/runs/${second}/execute`]);
  console.log('ok');
})().catch(error => { console.error(error); process.exit(1); });
"""


def test_a_recompile_withdraws_the_plan_and_each_run_is_new() -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is required for UI handler tests")
    result = subprocess.run(
        [node, "-", str(UI)], input=HARNESS, capture_output=True, text=True, timeout=60
    )
    assert result.returncode == 0, result.stderr or result.stdout
    assert "ok" in result.stdout
