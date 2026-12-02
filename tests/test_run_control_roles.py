"""Run control labels a created run by its protocol role, not as waiting to start.

Issue #141: a protocol's template run and the cells the protocol left unstarted
were listed as ``<id> (created)`` under help text calling them "waiting to
start", which reads as a queue that drains on its own. Nothing starts them: the
template is only named by the build and experiment, and a created cell starts
only when something dispatches it. The role is read from what the server already
stores, ``GET /experiments`` and a run's ``experiment_id``; the status always
comes first, and a failed experiments read falls back to "created; not started".

The tests drive the page's handlers with ``request`` stubbed, in the Node ``vm``
harness of ``tests/test_run_control_ui.py``, so no provider is called.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
UI = ROOT / "src" / "genesis" / "static" / "ui.html"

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
vm.runInThisContext(html.match(/<script>([\s\S]*?)<\/script>/)[1]);
const calls = [];
const field = (id) => document.getElementById(id);
const optionValues = () => field('control-run').children.map(option => option.value);
const optionText = () => field('control-run').children.map(option => option.textContent);
const shown = () => JSON.parse(field('control-output').textContent);
// Serve a fixed run list, a fixed GET /experiments reply (an Array, any other
// value, or an Error to throw), and each run's own payload for /runs/<id>.
const serve = (runs, experimentReply) => {
  request = async (url) => {
    calls.push(url);
    if (url === '/experiments') {
      if (experimentReply instanceof Error) throw experimentReply;
      return experimentReply;
    }
    if (url === '/runs') return runs;
    const match = url.match(/^\/runs\/(.+)$/);
    if (match) {
      const found = runs.find(run => run.id === decodeURIComponent(match[1]));
      if (found) return found;
    }
    throw new Error('unexpected ' + url);
  };
};
"""


def _run(script: str) -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is required for UI handler tests")
    result = subprocess.run(
        [node, "-", str(UI)],
        input=PRELUDE + script,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr or result.stdout
    assert "ok" in result.stdout


def test_created_runs_are_labelled_by_their_protocol_role_and_order_is_kept() -> None:
    _run(
        r"""
const runs = [
  {id:'template', status:'created'},
  {id:'template-cell-1', status:'created', experiment_id:'template'},
  {id:'template-world-cell-1', status:'created', experiment_id:'template-world',
   initialization_id:'world'},
  {id:'plain', status:'created'},
  {id:'paused-template', status:'paused'},
  {id:'failed-cell', status:'failed', experiment_id:'template'},
];
serve(runs, [{id:'template'}, {id:'template-world'}, {id:'paused-template'}]);
(async () => {
  await refreshControlRuns();
  assert.deepEqual(optionValues(), runs.map(run => run.id),
    'the same runs are listed in the server order');
  assert.deepEqual(optionText(), [
    'template (protocol template; not dispatched by the protocol)',
    'template-cell-1 (protocol cell; not started)',
    'template-world-cell-1 (protocol cell; not started)',
    'plain (created; not started)',
    'paused-template (paused)',
    'failed-cell (failed)',
  ], 'a created run is labelled by its role; status comes first for a template or cell');
  console.log('ok');
})().catch(error => { console.error(error); process.exit(1); });
"""
    )


def test_a_failed_experiments_read_still_lists_the_runs_and_falls_back() -> None:
    _run(
        r"""
const runs = [
  {id:'template', status:'created'},
  {id:'template-cell-1', status:'created', experiment_id:'template'},
  {id:'plain', status:'created'},
  {id:'failed-cell', status:'failed', experiment_id:'template'},
];
serve(runs, new Error('EXPERIMENTS: unavailable'));
(async () => {
  await refreshControlRuns();
  assert.deepEqual(optionValues(), runs.map(run => run.id),
    'a failed experiments read does not replace the run list');
  assert.deepEqual(optionText(), [
    'template (created; not started)',
    'template-cell-1 (protocol cell; not started)',
    'plain (created; not started)',
    'failed-cell (failed)',
  ], 'only the template label is lost, and no error replaces the runs');
  assert.ok(calls.includes('/experiments') && calls.includes('/runs'));
  console.log('ok');
})().catch(error => { console.error(error); process.exit(1); });
"""
    )


def test_experiments_that_is_not_a_list_still_lists_the_runs_and_falls_back() -> None:
    _run(
        r"""
const runs = [
  {id:'template', status:'created'},
  {id:'template-cell-1', status:'created', experiment_id:'template'},
];
serve(runs, {items:[{id:'template'}]});
(async () => {
  await refreshControlRuns();
  assert.deepEqual(optionValues(), ['template', 'template-cell-1']);
  assert.deepEqual(optionText(), [
    'template (created; not started)',
    'template-cell-1 (protocol cell; not started)',
  ], 'a non-list experiments response is a fallback, not a role');
  console.log('ok');
})().catch(error => { console.error(error); process.exit(1); });
"""
    )


def test_a_created_template_and_cell_keep_cancel_and_disable_pause_and_resume() -> None:
    _run(
        r"""
const runs = [
  {id:'template', status:'created'},
  {id:'template-cell-1', status:'created', experiment_id:'template'},
];
serve(runs, [{id:'template'}]);
(async () => {
  await refreshControlRuns();
  for (const id of ['template', 'template-cell-1']) {
    field('control-run').value = id;
    await showRunControl();
    assert.equal(field('control-cancel').disabled, false, id + ' can still be cancelled');
    assert.equal(field('control-pause').disabled, true, id + ' is not running');
    assert.equal(field('control-resume').disabled, true, id + ' is not paused or running');
  }
  console.log('ok');
})().catch(error => { console.error(error); process.exit(1); });
"""
    )


def test_a_created_cell_names_the_protocol_to_run_again_but_no_other_run_does() -> None:
    _run(
        r"""
const runs = [
  {id:'template', status:'created'},
  {id:'template-cell-1', status:'created', experiment_id:'template'},
  {id:'template-world-cell-1', status:'created', experiment_id:'template-world',
   initialization_id:'world'},
  {id:'plain', status:'created'},
  {id:'failed-cell', status:'failed', experiment_id:'template'},
  {id:'running-cell', status:'running', experiment_id:'template'},
];
serve(runs, [{id:'template'}, {id:'template-world'}]);
(async () => {
  await refreshControlRuns();
  for (const id of ['template-cell-1', 'template-world-cell-1']) {
    field('control-run').value = id;
    await showRunControl();
    const note = shown().protocol_note;
    assert.match(note, /^Protocol template created this cell and did not start it\./,
      id + ' names the template, not the world experiment');
    assert.match(note, /running that protocol again with the same settings dispatches this cell/i);
  }
  for (const id of ['template', 'plain', 'failed-cell', 'running-cell']) {
    field('control-run').value = id;
    await showRunControl();
    assert.ok(!('protocol_note' in shown()),
      id + ' shows no rerun note: it is not a created protocol cell');
  }
  console.log('ok');
})().catch(error => { console.error(error); process.exit(1); });
"""
    )


def test_the_readme_step_labels_created_runs_by_role_and_sends_a_cell_to_its_protocol() -> None:
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    run_section = text.split("## 3. Run", 1)[1].split("\n## ", 1)[0]
    step5 = next(line for line in run_section.splitlines() if line.startswith("5. **Run control**"))
    assert "running, paused or created run" in step5
    assert "waiting" not in step5
    assert "(protocol template; not dispatched by the protocol)" in step5
    assert "(protocol cell; not started)" in step5
    assert "(created; not started)" in step5
    assert "run that protocol again with the same settings" in step5


def test_the_architecture_run_summary_names_created_run_roles() -> None:
    page = ROOT / "docs" / "GENESIS_Architecture.md"
    if not page.exists():
        pytest.skip("docs/ is private and absent from this checkout")
    line = next(
        line
        for line in page.read_text(encoding="utf-8").splitlines()
        if line.startswith("Models (profile")
    )
    assert "labels a created run by its protocol role" in line
