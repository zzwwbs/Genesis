"""Run control lists failed runs and shows a failed run's recorded reason.

The issue's guarantee is that a selected run's reason is exactly what its latest
execution records: ``failed_by`` for a failed run (or a plain statement that
GENESIS did not record one), and the process, actors, phase and error of an
``output_invalid`` pause. A provider pause keeps the line it had before.

The tests drive the page's own handlers with ``request`` stubbed, in the Node
``vm`` harness of ``tests/test_run_control_ui.py``, so no provider is called.
"""

from __future__ import annotations

import re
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
const shown = () => JSON.parse(field('control-output').textContent);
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


def test_run_control_offers_running_paused_created_and_failed_runs_in_order() -> None:
    _run(
        r"""
request = async (url) => {
  calls.push(url);
  if (url === '/experiments') return [];
  if (url === '/runs') return [
    {id:'running-run', status:'running'},
    {id:'completed-run', status:'completed'},
    {id:'paused-run', status:'paused'},
    {id:'cancelled-run', status:'cancelled'},
    {id:'created-run', status:'created'},
    {id:'failed-run', status:'failed'},
  ];
  if (url === '/runs/running-run') return {id:'running-run', status:'running'};
  throw new Error('unexpected ' + url);
};
(async () => {
  await refreshControlRuns();
  assert.deepEqual(optionValues(),
    ['running-run', 'paused-run', 'created-run', 'failed-run'],
    'the four statuses run control can report are listed, in the server order');
  assert.deepEqual(field('control-run').children.map(option => option.textContent),
    ['running-run (running)', 'paused-run (paused)',
     'created-run (created; not started)', 'failed-run (failed)'],
    'the option text keeps the id and status, and says a created run is not started');
  console.log('ok');
})().catch(error => { console.error(error); process.exit(1); });
"""
    )


def test_an_empty_refresh_says_no_run_is_running_paused_created_or_failed() -> None:
    _run(
        r"""
request = async (url) => {
  if (url === '/experiments') return [];
  if (url === '/runs') return [
    {id:'done', status:'completed'},
    {id:'gone', status:'cancelled'},
  ];
  throw new Error('unexpected ' + url);
};
(async () => {
  await refreshControlRuns();
  assert.deepEqual(optionValues(), [], 'completed and cancelled runs are not offered');
  assert.equal(field('control-output').textContent,
    'No run is running, paused, created or failed.');
  assert.equal(field('control-pause').disabled, true);
  assert.equal(field('control-resume').disabled, true);
  assert.equal(field('control-cancel').disabled, true);
  console.log('ok');
})().catch(error => { console.error(error); process.exit(1); });
"""
    )


def test_the_initial_text_names_created_runs_and_never_says_waiting_to_start() -> None:
    page = UI.read_text(encoding="utf-8")
    match = re.search(r'<pre id="control-output">([^<]*)</pre>', page)
    assert match is not None, "the Run tab has no initial control-output text"
    assert "running, paused, created or failed" in match.group(1)
    assert "waiting to start" not in page


def test_the_readme_step_says_failed_runs_show_why_they_failed() -> None:
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    run_section = text.split("## 3. Run", 1)[1].split("\n## ", 1)[0]
    step5 = next(line for line in run_section.splitlines() if line.startswith("5. **Run control**"))
    assert "Failed runs are listed too" in step5
    assert "failed_by" in step5
    assert "process, actors, phase and error" in step5
    assert "did not record the reason" in step5
    assert "with its controls disabled" in step5
    assert "with the process, actors and phase it was working on" in step5


def test_the_architecture_ui_line_names_failed_run_reasons_and_pause_details() -> None:
    page = ROOT / "docs" / "GENESIS_Architecture.md"
    if not page.exists():
        pytest.skip("docs/ is private and absent from this checkout")
    line = next(
        line
        for line in page.read_text(encoding="utf-8").splitlines()
        if line.startswith("Models (profile")
    )
    assert "run control lists failed runs with their recorded reason" in line
    assert "output-invalid pause's process, actors and phase" in line


def test_a_failed_run_shows_the_latest_process_reason_and_disabled_controls() -> None:
    _run(
        r"""
const failedBy = {kind:'process_failed', process_id:'p1', actors:['a1', 'a2'],
  phase:'decide', invocation_id:'inv-1', attempt:3, event_id:'ev-3', error:'E',
  at:'2026-11-28T22:00:00Z'};
request = async (url) => {
  if (url === '/runs') return [{id:'r1', status:'failed'}];
  if (url === '/runs/r1') return {id:'r1', status:'failed', version:4,
    executions:[{started_at:'2026-11-28T21:00:00Z'}, {failed_by:failedBy}]};
  throw new Error('unexpected ' + url);
};
(async () => {
  await refreshControlRuns();
  field('control-run').value = 'r1';
  await showRunControl();
  const out = shown();
  assert.equal(out.run_id, 'r1');
  assert.equal(out.status, 'failed');
  assert.deepEqual(out.failed_because, {
    kind:'process_failed', process_id:'p1', actors:['a1', 'a2'],
    phase:'decide', error:'E',
  });
  for (const key of ['invocation_id', 'attempt', 'event_id', 'at'])
    assert.ok(!(key in out.failed_because), key + ' is not part of the shown reason');
  assert.equal(field('control-pause').disabled, true);
  assert.equal(field('control-resume').disabled, true);
  assert.equal(field('control-cancel').disabled, true);
  console.log('ok');
})().catch(error => { console.error(error); process.exit(1); });
"""
    )


def test_a_run_error_or_refusal_shows_only_kind_and_error() -> None:
    _run(
        r"""
const reason = (kind, error) => ({kind, process_id:null, actors:null, phase:null,
  invocation_id:null, attempt:null, event_id:null, error, at:'2026-11-28T22:00:00Z'});
request = async (url) => {
  if (url === '/runs') return [{id:'r1', status:'failed'}, {id:'r2', status:'failed'}];
  if (url === '/runs/r1') return {id:'r1', status:'failed', executions:[
    {failed_by:reason('run_error', 'boom')}]};
  if (url === '/runs/r2') return {id:'r2', status:'failed', executions:[
    {failed_by:reason('refused', 'refused before it started')}]};
  throw new Error('unexpected ' + url);
};
(async () => {
  await refreshControlRuns();
  field('control-run').value = 'r1';
  await showRunControl();
  assert.deepEqual(shown().failed_because, {kind:'run_error', error:'boom'});
  field('control-run').value = 'r2';
  await showRunControl();
  assert.deepEqual(shown().failed_because,
    {kind:'refused', error:'refused before it started'});
  console.log('ok');
})().catch(error => { console.error(error); process.exit(1); });
"""
    )


def test_a_failed_run_without_a_latest_reason_says_it_was_not_recorded() -> None:
    _run(
        r"""
request = async (url) => {
  if (url === '/runs') return [
    {id:'no-reason', status:'failed'},
    {id:'no-executions', status:'failed'},
    {id:'earlier-only', status:'failed'},
  ];
  if (url === '/runs/no-reason') return {id:'no-reason', status:'failed',
    executions:[{started_at:'2026-11-28T21:00:00Z'}]};
  if (url === '/runs/no-executions') return {id:'no-executions', status:'failed',
    executions:[]};
  if (url === '/runs/earlier-only') return {id:'earlier-only', status:'failed',
    executions:[
      {failed_by:{kind:'run_error', process_id:null, actors:null, phase:null,
                  error:'the earlier failure', at:'2026-11-28T20:00:00Z'}},
      {started_at:'2026-11-28T21:00:00Z'},
    ]};
  throw new Error('unexpected ' + url);
};
(async () => {
  await refreshControlRuns();
  for (const id of ['no-reason', 'no-executions', 'earlier-only']) {
    field('control-run').value = id;
    await showRunControl();
    const out = shown();
    assert.equal(typeof out.failed_because, 'string',
      id + ' says in words that no reason was recorded');
    assert.match(out.failed_because, /reason.*not recorded/i);
    assert.ok(!field('control-output').textContent.includes('the earlier failure'),
      id + ' does not reach back to an earlier execution');
  }
  console.log('ok');
})().catch(error => { console.error(error); process.exit(1); });
"""
    )


def test_an_output_invalid_pause_names_the_process_actors_and_phase() -> None:
    _run(
        r"""
const pausedBy = {kind:'output_invalid', status:null, process_id:'p1',
  actors:['a1'], phase:'decide', invocation_id:'inv-1', attempt:2, event_id:'ev-2',
  error:'OUTPUT_VALIDATION_FAILED: 1 validation error on attempt 2 of 3; ' +
        'the details are in event ev-2'};
request = async (url) => {
  if (url === '/runs') return [{id:'r1', status:'paused'}];
  if (url === '/runs/r1') return {id:'r1', status:'paused', version:2,
    executions:[{paused_by:pausedBy}]};
  throw new Error('unexpected ' + url);
};
(async () => {
  await refreshControlRuns();
  field('control-run').value = 'r1';
  await showRunControl();
  const out = shown();
  assert.equal(out.paused_because, `output_invalid: ${pausedBy.error}`);
  assert.equal(out.process_id, 'p1');
  assert.deepEqual(out.actors, ['a1']);
  assert.equal(out.phase, 'decide');
  assert.ok(!('failed_because' in out));
  assert.equal(field('control-resume').disabled, false);
  assert.equal(field('control-pause').disabled, true);
  assert.equal(field('control-cancel').disabled, false);
  console.log('ok');
})().catch(error => { console.error(error); process.exit(1); });
"""
    )


def test_a_provider_pause_is_shown_exactly_as_before() -> None:
    _run(
        r"""
const error = 'PROVIDER_HTTP: provider returned HTTP 402: Insufficient Balance';
request = async (url) => {
  if (url === '/runs') return [
    {id:'paused-run', status:'paused'},
    {id:'running-run', status:'running'},
    {id:'created-run', status:'created'},
  ];
  if (url === '/runs/paused-run') return {id:'paused-run', status:'paused', version:7,
    executions:[{paused_by:{kind:'provider_credit', status:402, error}}]};
  if (url === '/runs/running-run') return {id:'running-run', status:'running',
    executions:[{started_at:'2026-11-28T21:00:00Z'}]};
  if (url === '/runs/created-run') return {id:'created-run', status:'created'};
  throw new Error('unexpected ' + url);
};
(async () => {
  await refreshControlRuns();
  // The object the base page builds for the same response: the same line, and
  // no process, actors, phase or failed reason beside it.
  field('control-run').value = 'paused-run';
  await showRunControl();
  assert.deepEqual(shown(), {
    run_id:'paused-run',
    status:'paused',
    paused_because:`provider_credit (HTTP 402): ${error}`,
  });

  for (const id of ['running-run', 'created-run']) {
    field('control-run').value = id;
    await showRunControl();
    const out = shown();
    for (const key of ['process_id', 'actors', 'phase', 'failed_because'])
      assert.ok(!(key in out), id + ' shows no ' + key);
  }
  console.log('ok');
})().catch(error => { console.error(error); process.exit(1); });
"""
    )
