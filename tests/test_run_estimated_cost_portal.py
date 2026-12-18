"""Run control shows a run's estimated cost, and warns when it is incomplete.

Issue #215 (``replay-boundaries`` slice 10, ``run-estimated-cost-portal``):
#213 put ``estimated_cost_summary`` on ``GET /runs/{run_id}``. The portal's
Run control panel did not show it. ``showRunControl`` in
``src/genesis/static/ui.html`` now adds two keys to the ``control-output``
object: ``estimated_cost``, the summary's six numeric fields as received, and
``estimated_cost_warning``, a sentence present exactly when the summary is
shown and ``incomplete`` is not ``false``. A response without a readable
summary is shown as the base page shows it.

The panel cases drive the page's own handlers in the Node ``vm`` harness of
``tests/test_portal_run_reasons.py`` with ``request`` stubbed, and skip without
``node``. The producer-to-consumer cases build a real run with the helpers of
``tests/test_run_estimated_cost_summary.py`` (a faked provider opener; nothing
leaves the machine), read it through ``TestClient`` and hand that JSON to the
harness.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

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
const shown = () => JSON.parse(field('control-output').textContent);
const NUMERIC = ['total', 'priced_results', 'unpriced_results', 'discarded_priced',
  'discarded_unpriced', 'discarded_unknown'];
const withoutCost = (out) => {
  const copy = {...out};
  delete copy.estimated_cost;
  delete copy.estimated_cost_warning;
  return copy;
};
const buttons = () => ({
  pause: field('control-pause').disabled,
  resume: field('control-resume').disabled,
  cancel: field('control-cancel').disabled,
});
// The runs the stub serves, by id; each test fills it. A run whose entry has
// the key ``estimated_cost_summary`` carries it, whatever it holds.
const RUNS = {};
request = async (url, options = {}) => {
  calls.push({url, options});
  if (url === '/experiments') return [];
  if (url === '/runs') return Object.values(RUNS).map(run => ({id:run.id, status:run.status}));
  const id = decodeURIComponent(url.replace(/^\/runs\//, ''));
  if (url.startsWith('/runs/') && !id.includes('/') && RUNS[id])
    return JSON.parse(JSON.stringify(RUNS[id]));
  if (/^\/runs\/[^/]+\/(pause|resume|cancel)$/.test(url)) return {};
  throw new Error('unexpected ' + url);
};
async function select(id) {
  field('control-run').value = id;
  await showRunControl();
  return shown();
}
const done = (body) => body().then(() => console.log('ok'))
  .catch(error => { console.error(error); process.exit(1); });
"""

RUN_SHAPES = r"""
const providerError = 'PROVIDER_HTTP: provider returned HTTP 402: Insufficient Balance';
const failedBy = {kind:'process_failed', process_id:'p1', actors:['a1', 'a2'],
  phase:'decide', invocation_id:'inv-1', attempt:3, event_id:'ev-3', error:'E',
  at:'2026-11-28T22:00:00Z'};
const invalidPause = {kind:'output_invalid', status:null, process_id:'p9',
  actors:['a9'], phase:'vote', invocation_id:'inv-9', attempt:2, event_id:'ev-9',
  error:'OUTPUT_VALIDATION_FAILED: 1 validation error on attempt 2 of 2'};
const SHAPES = {
  'paused-run': {id:'paused-run', status:'paused', version:7,
    executions:[{paused_by:{kind:'provider_credit', status:402, error:providerError}}]},
  'invalid-run': {id:'invalid-run', status:'paused', version:3,
    executions:[{paused_by:invalidPause}]},
  'failed-run': {id:'failed-run', status:'failed', version:4,
    executions:[{started_at:'2026-11-28T21:00:00Z'}, {failed_by:failedBy}]},
  'running-run': {id:'running-run', status:'running', version:5,
    executions:[{started_at:'2026-11-28T21:00:00Z'}]},
  'created-run': {id:'created-run', status:'created', version:1},
};
const put = (id, extra) => { RUNS[id] = {...SHAPES[id], ...extra}; };
const unput = (id) => { RUNS[id] = {...SHAPES[id]}; };
"""


def _run(script: str, data: Any = None) -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is required for UI handler tests")
    source = PRELUDE + RUN_SHAPES + f"const DATA = {json.dumps(data)};\n" + script
    result = subprocess.run(
        [node, "-", str(UI)],
        input=source,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr or result.stdout
    assert "ok" in result.stdout


# -- criterion 1: a complete summary is shown, and nothing else changes ---------


def test_a_complete_summary_is_shown_without_a_warning() -> None:
    _run(
        r"""
done(async () => {
  const summary = {total:0.25, priced_results:2, unpriced_results:0, discarded_priced:1,
    discarded_unpriced:0, discarded_unknown:0, incomplete:false};
  for (const id of ['paused-run', 'failed-run', 'running-run', 'created-run']) {
    unput(id);
    await refreshControlRuns();
    const before = await select(id);
    put(id, {estimated_cost_summary:summary});
    const out = await select(id);
    assert.deepEqual(out.estimated_cost, {total:0.25, priced_results:2, unpriced_results:0,
      discarded_priced:1, discarded_unpriced:0, discarded_unknown:0},
      id + ' shows the six numeric fields as received, without incomplete');
    assert.ok(!('estimated_cost_warning' in out), id + ' shows no warning');
    assert.deepEqual(withoutCost(out), before,
      id + "'s other keys are what the base page shows without the summary");
  }
});
"""
    )


# -- criterion 2: the guarantee — an incomplete total carries its warning -------


def test_an_incomplete_summary_warns_and_names_each_missing_count() -> None:
    _run(
        r"""
done(async () => {
  const summary = {total:0.25, priced_results:2, unpriced_results:1, discarded_priced:0,
    discarded_unpriced:2, discarded_unknown:3, incomplete:true};
  put('running-run', {estimated_cost_summary:summary});
  await refreshControlRuns();
  const out = await select('running-run');
  assert.deepEqual(out.estimated_cost, {total:0.25, priced_results:2, unpriced_results:1,
    discarded_priced:0, discarded_unpriced:2, discarded_unknown:3});
  const warning = out.estimated_cost_warning;
  assert.equal(typeof warning, 'string', 'the warning is a sentence');
  assert.match(warning, /incomplete/i);
  assert.match(warning, /\b1\b[^0-9]{0,40}result[^0-9]{0,40}unpriced/i,
    'the unpriced results are counted beside what they are');
  assert.match(warning, /\b2\b[^0-9]{0,40}discarded[^0-9]{0,40}unpriced/i,
    'the unpriced discarded calls are counted beside what they are');
  assert.match(warning, /\b3\b[^0-9]{0,40}discarded[^0-9]{0,40}unknown/i,
    'the discarded calls of unknown cost are counted beside what they are');
});
"""
    )


# -- criterion 3: the warning follows ``incomplete`` alone ----------------------


def test_incomplete_true_with_zero_counts_still_warns() -> None:
    _run(
        r"""
done(async () => {
  put('paused-run', {estimated_cost_summary:{total:0.5, priced_results:3,
    unpriced_results:0, discarded_priced:0, discarded_unpriced:0, discarded_unknown:0,
    incomplete:true}});
  await refreshControlRuns();
  const out = await select('paused-run');
  assert.equal(out.estimated_cost.total, 0.5);
  assert.equal(typeof out.estimated_cost_warning, 'string');
  assert.match(out.estimated_cost_warning, /incomplete/i);
});
"""
    )


def test_incomplete_false_with_unpriced_results_does_not_warn() -> None:
    _run(
        r"""
done(async () => {
  put('paused-run', {estimated_cost_summary:{total:0.5, priced_results:3,
    unpriced_results:4, discarded_priced:0, discarded_unpriced:5, discarded_unknown:6,
    incomplete:false}});
  await refreshControlRuns();
  const out = await select('paused-run');
  assert.deepEqual(out.estimated_cost, {total:0.5, priced_results:3, unpriced_results:4,
    discarded_priced:0, discarded_unpriced:5, discarded_unknown:6});
  assert.ok(!('estimated_cost_warning' in out), 'the counts alone never warn');
});
"""
    )


@pytest.mark.parametrize(
    "incomplete",
    ["missing", None, "false", "yes", 0, 1],
    ids=["missing", "null", "string-false", "string-yes", "zero", "one"],
)
def test_an_incomplete_that_is_not_a_boolean_warns_that_completeness_is_unknown(
    incomplete: Any,
) -> None:
    _run(
        r"""
done(async () => {
  const summary = {total:0.5, priced_results:3, unpriced_results:0, discarded_priced:0,
    discarded_unpriced:0, discarded_unknown:0};
  if (DATA !== 'missing') summary.incomplete = DATA;
  put('running-run', {estimated_cost_summary:summary});
  await refreshControlRuns();
  const out = await select('running-run');
  assert.deepEqual(out.estimated_cost, {total:0.5, priced_results:3, unpriced_results:0,
    discarded_priced:0, discarded_unpriced:0, discarded_unknown:0});
  const warning = out.estimated_cost_warning;
  assert.equal(typeof warning, 'string', 'a summary that does not say is not complete');
  assert.match(warning, /(does not|doesn't|do not) say whether/i);
  assert.match(warning, /complete/i);
});
""",
        data=incomplete,
    )


# -- criterion 4: no readable summary shows the panel as the base page does ----


@pytest.mark.parametrize(
    "summary",
    ["absent", None, [], [1, 2], "0.25", 0.25, 0, True],
    ids=["absent", "null", "empty-array", "array", "string", "number", "zero", "boolean"],
)
def test_an_absent_or_unreadable_summary_leaves_the_panel_as_before(summary: Any) -> None:
    _run(
        r"""
done(async () => {
  for (const id of ['paused-run', 'failed-run', 'running-run', 'created-run']) {
    unput(id);
    await refreshControlRuns();
    const before = await select(id);
    if (DATA !== 'absent') put(id, {estimated_cost_summary:DATA});
    const out = await select(id);
    assert.ok(!('estimated_cost' in out), id + ' shows no estimated_cost');
    assert.ok(!('estimated_cost_warning' in out), id + ' shows no warning');
    assert.deepEqual(out, before, id + ' is shown exactly as without the key');
  }
  // The provider pause keeps the exact object the base page builds.
  if (DATA !== 'absent') put('paused-run', {estimated_cost_summary:DATA});
  assert.deepEqual(await select('paused-run'), {
    run_id:'paused-run',
    status:'paused',
    paused_because:`provider_credit (HTTP 402): ${providerError}`,
  });
});
""",
        data=summary,
    )


# -- criterion 5: a created run's empty summary, and a summary missing fields ---


def test_a_created_runs_empty_summary_shows_a_null_total_and_no_warning() -> None:
    _run(
        r"""
done(async () => {
  put('created-run', {estimated_cost_summary:{total:null, priced_results:0,
    unpriced_results:0, discarded_priced:0, discarded_unpriced:0, discarded_unknown:0,
    incomplete:false}});
  await refreshControlRuns();
  const out = await select('created-run');
  assert.ok('estimated_cost' in out);
  assert.ok('total' in out.estimated_cost, 'a null total is shown as null, not dropped');
  assert.equal(out.estimated_cost.total, null);
  for (const key of NUMERIC.slice(1)) assert.equal(out.estimated_cost[key], 0, key);
  assert.ok(!('estimated_cost_warning' in out));
});
"""
    )


def test_a_summary_missing_fields_shows_the_fields_it_has_without_throwing() -> None:
    _run(
        r"""
done(async () => {
  for (const summary of [
    {total:0.1, priced_results:1, incomplete:false},
    {unpriced_results:2, incomplete:true},
    {},
  ]) {
    unput('failed-run');
    await refreshControlRuns();
    const before = await select('failed-run');
    put('failed-run', {estimated_cost_summary:summary});
    const out = await select('failed-run');
    assert.equal(out.run_id, 'failed-run', 'the run is still shown');
    assert.equal(out.status, 'failed');
    assert.deepEqual(withoutCost(out), before, 'the status and reason are not replaced');
    const expected = {};
    for (const key of NUMERIC) if (key in summary) expected[key] = summary[key];
    assert.deepEqual(out.estimated_cost, expected, 'only the fields it has are shown');
    assert.equal('estimated_cost_warning' in out, summary.incomplete !== false,
      'a warning unless the summary said it is complete');
  }
});
"""
    )


# -- criterion 6: every selectable status shows the cost beside its reasons ----


def test_every_selectable_status_shows_the_cost_beside_its_reasons() -> None:
    _run(
        r"""
done(async () => {
  const summary = {total:0.25, priced_results:2, unpriced_results:1, discarded_priced:0,
    discarded_unpriced:0, discarded_unknown:0, incomplete:true};
  for (const id of Object.keys(SHAPES)) put(id, {estimated_cost_summary:summary});
  await refreshControlRuns();
  for (const id of Object.keys(SHAPES)) {
    const out = await select(id);
    assert.equal(out.estimated_cost.total, 0.25, id + ' shows the total');
    assert.equal(typeof out.estimated_cost_warning, 'string', id + ' shows the warning');
  }
  const failed = await select('failed-run');
  assert.deepEqual(failed.failed_because, {kind:'process_failed', process_id:'p1',
    actors:['a1', 'a2'], phase:'decide', error:'E'});
  const invalid = await select('invalid-run');
  assert.equal(invalid.paused_because, `output_invalid: ${invalidPause.error}`);
  assert.equal(invalid.process_id, 'p9');
  assert.deepEqual(invalid.actors, ['a9']);
  assert.equal(invalid.phase, 'vote');
  const paused = await select('paused-run');
  assert.equal(paused.paused_because, `provider_credit (HTTP 402): ${providerError}`);
  assert.equal((await select('running-run')).status, 'running');
  assert.equal((await select('created-run')).status, 'created');
});
"""
    )


# -- criterion 7: the controls, the If-Match version and the requests ----------


def test_with_a_summary_the_controls_and_requests_are_unchanged() -> None:
    _run(
        r"""
done(async () => {
  const summary = {total:0.25, priced_results:2, unpriced_results:0, discarded_priced:1,
    discarded_unpriced:0, discarded_unknown:0, incomplete:false};
  const expected = {
    'running-run': {pause:false, resume:false, cancel:false},
    'paused-run': {pause:true, resume:false, cancel:false},
    'created-run': {pause:true, resume:true, cancel:false},
    'failed-run': {pause:true, resume:true, cancel:true},
  };
  for (const id of Object.keys(expected)) put(id, {estimated_cost_summary:summary});
  await refreshControlRuns();
  for (const [id, states] of Object.entries(expected)) {
    calls.length = 0;
    const out = await select(id);
    assert.ok('estimated_cost' in out, id + ' shows the cost');
    assert.deepEqual(buttons(), states, id + ' keeps its enabled states');
    assert.deepEqual(calls.map(c => c.url), ['/runs/' + id],
      id + ': selecting a run makes the one read it made before');
  }

  calls.length = 0;
  const shownRunning = await select('running-run');
  assert.ok('estimated_cost' in shownRunning);
  await pauseControlledRun();
  assert.deepEqual(calls.map(c => c.url),
    ['/runs/running-run', '/runs/running-run/pause', '/runs/running-run'],
    'a pause sends one write and refreshes once, as before');
  const pause = calls.find(c => c.url === '/runs/running-run/pause');
  assert.equal(pause.options.method, 'POST');
  assert.equal(pause.options.headers['If-Match'], '"5"',
    'the pause carries the version the panel showed');
});
"""
    )


# -- criterion 8: the real producer's JSON, shown by the page ------------------


def _api_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, priced: bool) -> dict[str, Any]:
    from fastapi.testclient import TestClient

    from genesis.app import create_app
    from tests.test_run_estimated_cost_summary import (
        GOOD,
        RUN,
        U1,
        U2,
        _execute_no_schema,
        _opener,
        _service,
    )

    script = _opener(monkeypatch)
    if priced:
        script.replies = [("free text one", U1), ("free text two", U2)]
    else:
        script.replies = [(GOOD, U1)]
    service = _service(tmp_path / "ws", priced=priced)
    try:
        if priced:
            _execute_no_schema(service)
        else:
            service.execute_run(RUN)
            assert service.get_run(RUN)["status"] == "completed"
        client = TestClient(create_app(service=service), base_url="http://127.0.0.1")
        got = client.get(f"/runs/{RUN}")
        assert got.status_code == 200, got.text
        body = got.json()
    finally:
        service.close()
    assert isinstance(body.get("estimated_cost_summary"), dict), body
    return dict(body)


SHOW_API_RUN = r"""
done(async () => {
  RUNS[DATA.id] = DATA;
  await refreshControlRuns();
  const out = await select(DATA.id);
  const summary = DATA.estimated_cost_summary;
  const expected = {...summary};
  delete expected.incomplete;
  assert.deepEqual(out.estimated_cost, expected,
    "the panel shows the response's summary without incomplete");
  if (summary.incomplete === false) {
    assert.ok(!('estimated_cost_warning' in out), 'a complete summary shows no warning');
  } else {
    assert.equal(typeof out.estimated_cost_warning, 'string', 'an incomplete one warns');
    assert.match(out.estimated_cost_warning, /incomplete/i);
  }
  assert.equal(out.estimated_cost.total, summary.total);
  assert.equal(out.run_id, DATA.id);
  assert.equal(out.status, DATA.status);
});
"""


def test_a_real_priced_runs_summary_is_shown_by_the_panel(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    body = _api_run(tmp_path, monkeypatch, priced=True)
    summary = body["estimated_cost_summary"]
    assert summary["incomplete"] is False, summary
    assert isinstance(summary["total"], float) and summary["total"] > 0
    _run(SHOW_API_RUN, data=body)


def test_a_real_unpriced_runs_summary_is_shown_with_its_warning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    body = _api_run(tmp_path, monkeypatch, priced=False)
    summary = body["estimated_cost_summary"]
    assert summary["incomplete"] is True, summary
    assert summary["total"] is None
    _run(SHOW_API_RUN, data=body)


# -- criterion 10: the README and the architecture page describe it ------------


def _readme_step5() -> str:
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    run_section = text.split("## 3. Run", 1)[1].split("\n## ", 1)[0]
    return next(line for line in run_section.splitlines() if line.startswith("5. **Run control**"))


def test_the_readme_run_control_step_describes_the_estimated_cost() -> None:
    step5 = _readme_step5()
    assert "estimated_cost_summary" in step5
    assert re.search(r"estimated cost", step5, re.IGNORECASE)
    assert re.search(r"\btotal\b", step5)
    for word in ("priced", "unpriced", "unknown"):
        assert re.search(rf"\b{word}\b", step5), word
    assert re.search(r"warn", step5, re.IGNORECASE)
    assert "incomplete" in step5


def _architecture_lines() -> list[str]:
    page = ROOT / "docs" / "GENESIS_Architecture.md"
    if not page.exists():
        pytest.skip("docs/ is private and absent from this checkout")
    return page.read_text(encoding="utf-8").splitlines()


def test_the_architecture_runs_item_names_the_summary_and_its_fields() -> None:
    lines = _architecture_lines()
    item = next(line for line in lines if line.startswith("- ") and "`/runs/{id}`" in line)
    assert "estimated_cost_summary" in item
    assert re.search(r"computed (on|when|at) (the |each )?read", item), item
    for name in (
        "total",
        "priced_results",
        "unpriced_results",
        "discarded_priced",
        "discarded_unpriced",
        "discarded_unknown",
        "incomplete",
    ):
        assert re.search(rf"\b{name}\b", item), name


def test_the_architecture_ui_run_part_names_the_cost_and_its_warning() -> None:
    lines = _architecture_lines()
    line = next(line for line in lines if line.startswith("Models (profile"))
    run_part = line.split(" · Run (", 1)[1].split(") · Outputs", 1)[0]
    assert re.search(r"estimated cost", run_part, re.IGNORECASE), run_part
    assert re.search(r"warn", run_part, re.IGNORECASE), run_part
    assert "incomplete" in run_part
