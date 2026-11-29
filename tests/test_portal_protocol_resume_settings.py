"""The protocol panel and Resume take parallel cells, workers and a concurrency cap.

The protocol route and the resume route already accept them, but the page sent
none: a protocol always ran its cells one at a time at each profile's own
concurrency, and a run paused by a rate limit could not resume at a lower one.
The tests drive the page's own handlers with `request` stubbed, as
tests/test_portal_run_settings.py does, so no provider is called.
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
  return {style:{}, children:[], textContent:'', value:'', checked:false, disabled:false,
    dataset:{}, classList:{toggle(){},remove(){},add(){},contains(){return false;}},
    appendChild(child){this.children.push(child);}, replaceChildren(){this.children=[];},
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
const field = name => document.getElementById(name);
const bodyOf = call => (call.options && call.options.body ? JSON.parse(call.options.body) : null);
const protocolCalls = () => calls.filter(c => /\/protocol$/.test(c.url));
const resumeCalls = () => calls.filter(c => /\/resume$/.test(c.url));
const postedRuns = () => calls.filter(c => c.url === '/runs' && c.options.method === 'POST');
const reset = () => { calls.length = 0; };
"""


def _run(script: str) -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is required for UI handler tests")
    result = subprocess.run(
        [node, "-", str(UI)],
        input=PRELUDE
        + "(async () => {"
        + script
        + "})().catch(error => { console.error(error); process.exit(1); });",
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr or result.stdout
    assert "ok" in result.stdout


PARSER = r"""
const giving = [
  ['', null],
  ['   ', null],
  ['8', 8],
  [' 8 ', 8],
  ['0', 0],
  ['65', 65],
  ['gemini=2, local=4', {gemini:2, local:4}],
  [' gemini = 2 , local = 4 ', {gemini:2, local:4}],
  ['a=b=2', {'a=b':2}],
];
for (const [text, expected] of giving) {
  assert.deepEqual(concurrencyOverride(text), expected, JSON.stringify(text));
}
const refused = ['abc', '4.5', '-1', 'gemini=', '=2', 'gemini=two', '4, gemini=2',
                 'gemini=2, gemini=3', 'gemini=2,', 'gemini=2,,local=4'];
for (const text of refused) {
  assert.throws(() => concurrencyOverride(text), Error, JSON.stringify(text));
}
console.log('ok');
"""


def test_one_parser_reads_both_override_fields_like_the_cli() -> None:
    _run(PARSER)


def test_the_panel_and_run_control_offer_the_new_fields() -> None:
    page = UI.read_text(encoding="utf-8")
    assert re.search(
        r'<label>Run cells in parallel\s*<input id="protocol-parallel" type="checkbox"'
        r'[^>]*onchange="invalidateProtocolPlan\(\)"',
        page,
    )
    workers = re.search(r'<label>Workers\s*<input id="protocol-max-workers"[^>]*>', page)
    assert workers
    # A number input sanitizes 'two' to '' in a real browser, so the panel took
    # the empty-Workers branch and sent the server's default instead of refusing
    # the text. Keep the raw text for protocolSettings() to check.
    assert 'type="text"' in workers.group(0)
    assert 'inputmode="numeric"' in workers.group(0)
    assert 'value="4"' in workers.group(0)
    assert 'oninput="invalidateProtocolPlan()"' in workers.group(0)
    override = re.search(
        r"<label>Model-call concurrency override \(N or profile=N, …\)\s*"
        r'<input id="protocol-max-concurrency"[^>]*oninput="invalidateProtocolPlan\(\)"',
        page,
    )
    assert override
    assert re.search(
        r"<label>Model-call concurrency override \(N or profile=N, …\)\s*"
        r'<input id="control-max-concurrency"',
        page,
    )


PROTOCOL = r"""
let refusal = null;
request = async (url, options = {}) => {
  calls.push({url, options});
  if (url === '/runs' && options.method === 'POST') return {id:'study-run', status:'created'};
  if (/\/protocol$/.test(url)) {
    if (refusal) throw new Error(refusal);
    return {status:'planned', runs:2};
  }
  throw new Error('unexpected ' + url);
};
field('study-id').value = 'study';
field('protocol-replications').value = '2';
field('protocol-worlds').value = 'w1, w2';
field('protocol-conditions').value = 'c1';
field('protocol-max-events').value = '100';

// Criterion 7: with every new field empty the bodies are today's.
reset();
await planProtocol();
assert.deepEqual(bodyOf(protocolCalls().at(-1)), {
  replications:2, initializations:['w1', 'w2'], only_conditions:['c1'], max_events:100, plan:true,
});
assert.equal(field('protocol-execute').disabled, false);
reset();
await executeProtocol();
assert.deepEqual(bodyOf(protocolCalls().at(-1)), {
  replications:2, initializations:['w1', 'w2'], only_conditions:['c1'], max_events:100,
}, 'an unticked parallel box leaves no new key in the execute body');

// Criterion 2: parallel, workers and a per-profile override travel to both requests.
field('protocol-parallel').checked = true;
field('protocol-max-workers').value = '3';
field('protocol-max-concurrency').value = 'gemini=2';
reset();
await planProtocol();
assert.deepEqual(bodyOf(protocolCalls().at(-1)), {
  replications:2, initializations:['w1', 'w2'], only_conditions:['c1'], max_events:100,
  parallel:true, max_workers:3, max_concurrency:{gemini:2}, plan:true,
});
reset();
await executeProtocol();
assert.deepEqual(bodyOf(protocolCalls().at(-1)), {
  replications:2, initializations:['w1', 'w2'], only_conditions:['c1'], max_events:100,
  parallel:true, max_workers:3, max_concurrency:{gemini:2},
}, 'execute sends exactly the settings the plan was quoted for');

// An unticked box sends neither parallel nor the workers field.
field('protocol-parallel').checked = false;
field('protocol-max-concurrency').value = '';
reset();
await planProtocol();
const unticked = bodyOf(protocolCalls().at(-1));
assert.ok(!('parallel' in unticked) && !('max_workers' in unticked), JSON.stringify(unticked));

// Parallel ticked with no Workers leaves the server's default of 4.
field('protocol-parallel').checked = true;
field('protocol-max-workers').value = '';
reset();
await planProtocol();
const defaultWorkers = bodyOf(protocolCalls().at(-1));
assert.equal(defaultWorkers.parallel, true);
assert.ok(!('max_workers' in defaultWorkers), JSON.stringify(defaultWorkers));

// Criterion 4: a refused Workers value sends no request at all, not even the run record.
for (const value of ['0', 'two']) {
  field('protocol-max-workers').value = value;
  reset();
  await planProtocol();
  assert.equal(calls.length, 0, `no request for workers '${value}'`);
  assert.match(field('protocol-output').textContent, /Workers/);
  assert.equal(field('protocol-execute').disabled, true);
}

// Criterion 4: a refused override at Plan sends no request.
field('protocol-max-workers').value = '2';
field('protocol-max-concurrency').value = 'abc';
reset();
await planProtocol();
assert.equal(calls.length, 0);
assert.match(field('protocol-output').textContent, /concurrency override/);
assert.equal(field('protocol-execute').disabled, true);

// A refused override at Execute dispatches nothing and withdraws the plan.
field('protocol-max-concurrency').value = 'gemini=1';
reset();
await planProtocol();
assert.equal(field('protocol-execute').disabled, false);
field('protocol-max-concurrency').value = '4, gemini=2';
reset();
await executeProtocol();
assert.equal(calls.length, 0);
assert.match(field('protocol-output').textContent, /either N or profile=N/);
assert.equal(field('protocol-execute').disabled, true);

// Criterion 3: changing each new field withdraws the quote and dispatches nothing.
for (const change of [
  () => { field('protocol-parallel').checked = true; },
  () => { field('protocol-max-workers').value = '7'; },
  () => { field('protocol-max-concurrency').value = ''; },
]) {
  field('protocol-parallel').checked = false;
  field('protocol-max-workers').value = '2';
  field('protocol-max-concurrency').value = '';
  reset();
  await planProtocol();
  assert.equal(field('protocol-execute').disabled, false);
  change();
  invalidateProtocolPlan();
  assert.equal(field('protocol-execute').disabled, true);
  reset();
  await executeProtocol();
  assert.equal(calls.length, 0);
  assert.match(field('protocol-output').textContent, /Plan again/);
}

// The server's refusal of the protocol request is shown, not swallowed.
refusal = 'MAX_CONCURRENCY: max_concurrency must be an integer between 1 and 64';
field('protocol-parallel').checked = false;
field('protocol-max-workers').value = '2';
field('protocol-max-concurrency').value = '65';
reset();
await planProtocol();
assert.match(field('protocol-output').textContent, /MAX_CONCURRENCY/);
assert.equal(field('protocol-execute').disabled, true);
console.log('ok');
"""


def test_the_protocol_panel_sends_the_new_settings_and_refuses_bad_input() -> None:
    _run(PROTOCOL)


RESUME = r"""
let refusal = null;
request = async (url, options = {}) => {
  calls.push({url, options});
  if (/\/resume$/.test(url)) {
    if (refusal) throw new Error(refusal);
    return {id:'study-run', status:'running'};
  }
  if (url === '/runs/study-run') {
    return {id:'study-run', status:'paused', version:1,
            executions:[{paused_by:{kind:'provider_rate_limit', status:429, error:'slow down'}}]};
  }
  throw new Error('unexpected ' + url);
};
field('study-id').value = 'study';
field('control-run').value = 'study-run';

// Criterion 5: one number and a per-profile mapping, as the CLI accepts them.
field('control-max-concurrency').value = '3';
setRunControls('paused');
reset();
await resumeControlledRun();
assert.deepEqual(bodyOf(resumeCalls().at(-1)), {max_concurrency:3});
assert.equal(resumeCalls().at(-1).options.method, 'POST');

field('control-max-concurrency').value = 'gemini=1';
setRunControls('paused');
reset();
await resumeControlledRun();
assert.deepEqual(bodyOf(resumeCalls().at(-1)), {max_concurrency:{gemini:1}});

// Criterion 7: an empty override leaves the resume body exactly as it was.
field('control-max-concurrency').value = '';
setRunControls('paused');
reset();
await resumeControlledRun();
assert.deepEqual(bodyOf(resumeCalls().at(-1)), {});

// Criterion 6: a refused override sends nothing and leaves Resume enabled.
field('control-max-concurrency').value = '4, gemini=2';
setRunControls('paused');
reset();
await resumeControlledRun();
assert.equal(resumeCalls().length, 0);
assert.match(field('control-output').textContent, /either N or profile=N/);
assert.equal(field('control-resume').disabled, false);

// The server's refusal of a sent 65 is shown, as today's errors are.
refusal = 'MAX_CONCURRENCY: max_concurrency must be an integer between 1 and 64';
field('control-max-concurrency').value = '65';
setRunControls('paused');
reset();
await resumeControlledRun();
assert.equal(resumeCalls().length, 1);
assert.match(field('control-output').textContent, /MAX_CONCURRENCY/);
console.log('ok');
"""


def test_run_control_resumes_with_the_override_or_refuses_it() -> None:
    _run(RESUME)


def test_the_readme_documents_the_protocol_and_resume_settings() -> None:
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    run_section = text.split("## 3. Run", 1)[1].split("\n## ", 1)[0]
    assert "Run cells in parallel" in run_section
    assert "Workers" in run_section
    assert "default 4" in run_section
    assert "only when parallel is ticked" in run_section
    assert "profile=N" in run_section
    assert "requires a new plan" in run_section
    step5 = next(line for line in run_section.splitlines() if line.startswith("5. **Run control**"))
    assert "beside **Resume**" in step5
    assert "N` or `profile=N" in step5
    endpoints = text.split("## 8. Useful endpoints", 1)[1].split("\n## ", 1)[0]
    protocol_row = next(
        line for line in endpoints.splitlines() if "Plan or realise a protocol" in line
    )
    assert "max_workers" in protocol_row
    assert "max_concurrency" in protocol_row


def test_the_architecture_ui_line_names_parallel_workers_and_resume_override() -> None:
    page = ROOT / "docs" / "GENESIS_Architecture.md"
    if not page.exists():
        pytest.skip("docs/ is private and absent from this checkout")
    line = next(
        line
        for line in page.read_text(encoding="utf-8").splitlines()
        if line.startswith("Models (profile")
    )
    assert "protocol plan/execute with parallel cells" in line
    assert "workers" in line
    assert "concurrency override" in line
    assert "resume a run with its own concurrency override" in line
