"""The UI acts on what it showed, never on something left over (2026-11-06 U6, U9).

- U6: the last compiled build stayed in memory when the study changed or a
  compile failed, so readback could read the previous study's build; and
  starting or resuming a specification session changed the study without
  saying so to the Run tab.
- U9: every write re-fetched the version immediately before sending it, so
  If-Match always matched: Cancel applied to whatever the run had become
  since the panel showed it, and saving a profile silently overwrote one
  edited elsewhere.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

UI = Path(__file__).parents[1] / "src/genesis/static/ui.html"

PRELUDE = r"""
const fs = require('fs'), vm = require('vm'), assert = require('assert/strict');
const elements = new Map();
function element() {
  return {style:{}, children:[], textContent:'', value:'', disabled:false, dataset:{},
    classList:{toggle(){},remove(){},add(){},contains(){return false;}},
    appendChild(child){this.children.push(child);}, replaceChildren(){this.children=[];},
    get options(){return this.children;},
    set innerHTML(value){this.children=[];}, get innerHTML(){return '';}};
}
global.document = {
  getElementById(id){if(!elements.has(id)) elements.set(id, element()); return elements.get(id);},
  createElement(){return element();}, querySelectorAll(){return [];},
};
global.location = {hash:''};
let confirmed = true, asked = [];
global.confirm = (message) => { asked.push(message); return confirmed; };
const html = fs.readFileSync(process.argv[2], 'utf8');
vm.runInThisContext(html.match(/<script>([\s\S]*?)<\/script>/)[1]);
const calls = [];
"""

U6 = r"""
renderElicitation = () => {};
loadElicitationWorkflow = async () => {};
performElicitationAction = async (_label, action) => action();
let compileFails = false;
request = async (url, options = {}) => {
  calls.push({url, options});
  if (url === '/compile') {
    if (compileFails) throw new Error('VALIDATION_ERROR: broken');
    return {path: '/abs/builds/' + JSON.parse(options.body).specification_id, warnings: []};
  }
  if (url.startsWith('/elicitation/sessions/')) {
    return {session_id: 's1', specification_id: 'study-b'};
  }
  return {};
};
(async () => {
  document.getElementById('study-id').value = 'study-a';
  await compileStudy();
  assert.equal(readbackBuildRef(), '/abs/builds/study-a');
  // Switching study forgets study A's build.
  document.getElementById('study-id').value = 'study-b';
  onStudyChanged();
  assert.equal(readbackBuildRef(), 'builds/study-b');
  // A failed compile does not leave the previous build in place either.
  document.getElementById('study-id').value = 'study-a';
  await compileStudy();
  compileFails = true;
  await compileStudy();
  assert.equal(readbackBuildRef(), 'builds/study-a');
  // Resuming a session on another study is a study change.
  document.getElementById('run').disabled = false;
  await resumeElicitation('s1');
  assert.equal(document.getElementById('study-id').value, 'study-b');
  assert.equal(document.getElementById('run').disabled, true);
  assert.equal(readbackBuildRef(), 'builds/study-b');
  console.log('ok');
})().catch(error => { console.error(error); process.exit(1); });
"""

U9 = r"""
let run = {id: 'r1', status: 'paused', version: 7, executions: []};
let profile = {id: 'p', version: 3};
request = async (url, options = {}) => {
  calls.push({url, options});
  if (url === '/runs') return [{id: 'r1', status: run.status}];
  if (url === '/runs/r1') return {...run};
  if (url === '/runs/r1/cancel' || url === '/runs/r1/pause') return {};
  if (url === '/llm/profiles' && options.method === 'POST') throw new Error('ALREADY_EXISTS: p');
  if (url === '/llm/profiles/p' && !options.method) return {...profile};
  if (url === '/llm/profiles/p' && options.method === 'PUT') return {...profile, version: 4};
  return {};
};
(async () => {
  await refreshControlRuns();
  document.getElementById('control-run').value = 'r1';
  await showRunControl();
  // The run moves on after the panel showed it ...
  run = {...run, status: 'running', version: 9};
  await cancelControlledRun();
  const cancel = calls.find(c => c.url === '/runs/r1/cancel');
  // ... so the cancel carries the version the researcher saw, and the server
  // refuses it rather than cancelling a run in a state nobody looked at.
  assert.equal(cancel.options.headers['If-Match'], '"7"');

  document.getElementById('profile-id').value = 'p';
  document.getElementById('provider-timeout').value = '60';
  // A profile this page has never shown is not overwritten without asking.
  confirmed = false;
  await saveModelProfile();
  assert.equal(calls.filter(c => c.options.method === 'PUT').length, 0);
  assert.ok(asked.some(message => /already exists/.test(message)));
  confirmed = true;
  await saveModelProfile();
  const put = calls.find(c => c.options.method === 'PUT');
  assert.equal(put.options.headers['If-Match'], '3');
  // Saving again sends the version this page last saw, not a fresh one.
  profile = {...profile, version: 6};
  await saveModelProfile();
  const second = calls.filter(c => c.options.method === 'PUT')[1];
  assert.equal(second.options.headers['If-Match'], '4');
  console.log('ok');
})().catch(error => { console.error(error); process.exit(1); });
"""


@pytest.mark.parametrize("script", [U6, U9], ids=["stale-build", "if-match"])
def test_the_ui_acts_on_what_it_showed(script: str) -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is required for UI handler tests")
    result = subprocess.run(
        [node, "-", str(UI)], input=PRELUDE + script, capture_output=True, text=True, timeout=60
    )
    assert result.returncode == 0, result.stderr or result.stdout
    assert "ok" in result.stdout
