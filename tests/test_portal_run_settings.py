"""The Models tab edits the settings a real-provider run needs, and loads them back.

The profile form sent none of a profile's operational settings, could not read a
saved profile into itself, and said above the pasted-key field that a key was
never saved. The tests drive the page's own handlers with `request` stubbed, as
tests/test_run_control_ui.py does, so no provider is called.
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
const sent = (call) => JSON.parse(call.options.body);
const posted = () =>
  calls.filter(c => c.url === '/llm/profiles' && c.options.method === 'POST').at(-1);
const put = () => calls.find(c => c.options.method === 'PUT');
const value = (name) => document.getElementById(name).value;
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


def test_the_models_form_offers_the_operational_fields_and_a_load() -> None:
    page = UI.read_text(encoding="utf-8")
    assert re.search(r"<label>[^<]*Max concurrency[^<]*<input id=\"max-concurrency\"", page)
    assert re.search(r"<label>[^<]*Max retries[^<]*<input id=\"max-retries\"", page)
    assert 'onclick="loadModelProfile()"' in page


def test_finding_10_sentence_is_gone_and_both_key_paths_are_stated() -> None:
    page = UI.read_text(encoding="utf-8")
    assert "never saved here" not in page
    paragraph = next(line for line in page.splitlines() if "The API key is supplied" in line)
    assert "environment variable" in paragraph
    assert "local profile store" in paragraph
    assert "never returned" in paragraph


SAVE = r"""
let refusal = null;
request = async (url, options = {}) => {
  calls.push({url, options});
  if (url === '/llm/profiles' && options.method === 'POST') {
    if (refusal) throw new Error(refusal);
    return {...sent({url, options}), version: 1};
  }
  throw new Error('unexpected ' + url);
};
(async () => {
  document.getElementById('profile-id').value = 'openai-default';
  document.getElementById('base-url').value = 'https://api.openai.com/v1';
  document.getElementById('model').value = 'gpt-4o-mini';
  document.getElementById('api-key-env').value = 'OPENAI_API_KEY';
  document.getElementById('temperature').value = '0.5';
  document.getElementById('max-tokens').value = '256';
  document.getElementById('provider-timeout').value = '60';
  document.getElementById('max-concurrency').value = '4';
  document.getElementById('max-retries').value = '2';

  await saveModelProfile();
  const filled = sent(posted());
  assert.equal(filled.max_concurrency, 4);
  assert.equal(filled.max_retries, 2);
  assert.equal(filled.parameters.temperature, 0.5);
  assert.equal(filled.parameters.max_tokens, 256);

  // An empty operational field resets it to its default, so it is sent as null.
  document.getElementById('max-concurrency').value = '';
  document.getElementById('max-retries').value = '';
  await saveModelProfile();
  const empty = sent(posted());
  assert.equal(empty.max_concurrency, null);
  assert.equal(empty.max_retries, null);

  // A server refusal is shown, not swallowed.
  refusal = 'MAX_CONCURRENCY: max_concurrency must be an integer between 1 and 64';
  document.getElementById('max-concurrency').value = '65';
  await saveModelProfile();
  assert.match(document.getElementById('model-output').textContent, /MAX_CONCURRENCY/);
  console.log('ok');
})().catch(error => { console.error(error); process.exit(1); });
"""


def test_the_form_saves_the_operational_fields_and_shows_a_refusal() -> None:
    _run(SAVE)


LOAD_AND_SAVE = r"""
const secret = 'sk-live-secret';
const profile = {id:'loaded', provider:'openai-compatible', base_url:'https://example.test/v1',
  model:'m', api_key_env:'EXAMPLE_KEY',
  parameters:{temperature:0.2, response_format:{type:'json_schema'}, max_completion_tokens:512},
  timeout:90, max_concurrency:4, max_retries:2, version:7, api_key:secret};
request = async (url, options = {}) => {
  calls.push({url, options});
  if (url === '/llm/profiles/loaded' && !options.method) return {...profile};
  if (url === '/llm/profiles' && options.method === 'POST')
    throw new Error('ALREADY_EXISTS: loaded');
  if (url === '/llm/profiles/loaded' && options.method === 'PUT')
    return {...sent({url, options}), version: 8};
  throw new Error('unexpected ' + url);
};
(async () => {
  document.getElementById('profile-id').value = 'loaded';
  await loadModelProfile();
  assert.equal(value('base-url'), 'https://example.test/v1');
  assert.equal(value('model'), 'm');
  assert.equal(value('api-key-env'), 'EXAMPLE_KEY');
  assert.equal(value('temperature'), '0.2');
  assert.equal(value('max-tokens'), '', 'a parameter the profile lacks is shown empty');
  assert.equal(value('provider-timeout'), '90');
  assert.equal(value('max-concurrency'), '4');
  assert.equal(value('max-retries'), '2');
  assert.equal(value('api-key-paste'), '');
  // The key a response carried appears on no part of the page.
  for (const [name, field] of elements) {
    assert.ok(!String(field.value).includes(secret), name);
    assert.ok(!String(field.textContent).includes(secret), name);
  }

  await saveModelProfile();
  assert.equal(asked.length, 0, 'a profile loaded on this page needs no overwrite question');
  const update = put();
  assert.equal(update.options.headers['If-Match'], '7');
  const saved = sent(update);
  assert.equal(saved.max_concurrency, 4);
  assert.equal(saved.max_retries, 2);
  assert.deepEqual(saved.parameters.response_format, {type:'json_schema'});
  assert.equal(saved.parameters.max_completion_tokens, 512);
  assert.equal(saved.parameters.temperature, 0.2);
  assert.ok(!('max_tokens' in saved.parameters), 'an empty form field removes that key');
  assert.equal(value('api-key-paste'), '', 'a save never puts the stored key back in the page');
  console.log('ok');
})().catch(error => { console.error(error); process.exit(1); });
"""


def test_loading_a_profile_fills_the_form_and_a_save_keeps_hidden_parameters() -> None:
    _run(LOAD_AND_SAVE)


IDENTITY = r"""
const profiles = {
  a: {id:'a', provider:'openai-compatible', base_url:'https://a.test/v1', model:'ma',
      api_key_env:'A_KEY', parameters:{temperature:0.2, response_format:{type:'json_schema'},
      max_completion_tokens:512}, timeout:90, max_concurrency:4, max_retries:2, version:7},
  b: {id:'b', provider:'openai-compatible', base_url:'https://b.test/v1', model:'mb',
      api_key_env:'B_KEY', parameters:{temperature:0.9}, timeout:30, max_concurrency:1,
      max_retries:3, version:5},
};
request = async (url, options = {}) => {
  calls.push({url, options});
  if (url === '/llm/profiles/a' && !options.method) return {...profiles.a};
  if (url === '/llm/profiles' && options.method === 'POST') throw new Error('ALREADY_EXISTS: b');
  if (url === '/llm/profiles/b' && !options.method) return {...profiles.b};
  if (url === '/llm/profiles/b' && options.method === 'PUT')
    return {...sent({url, options}), version: 6};
  throw new Error('unexpected ' + url);
};
(async () => {
  document.getElementById('profile-id').value = 'a';
  await loadModelProfile();
  // Changing the id after a load drops both the carried parameters and the version.
  document.getElementById('profile-id').value = 'b';
  await saveModelProfile();
  assert.equal(asked.length, 1, 'an existing profile this page did not load still asks');
  assert.match(asked[0], /already exists/);
  const update = put();
  assert.equal(update.url, '/llm/profiles/b');
  assert.equal(update.options.headers['If-Match'], '5', "B is saved at B's own version, not A's");
  const saved = sent(update);
  assert.deepEqual(saved.parameters, {temperature: 0.2});
  assert.ok(!('response_format' in saved.parameters));
  console.log('ok');
})().catch(error => { console.error(error); process.exit(1); });
"""


def test_a_loaded_profile_identity_does_not_follow_a_changed_id() -> None:
    _run(IDENTITY)


REFUSALS = r"""
request = async (url) => {
  calls.push({url});
  if (url === '/llm/profiles/pool') return {id:'pool', provider:'answer-pool'};
  if (url === '/llm/profiles/missing') throw new Error('NOT_FOUND: model profile missing');
  throw new Error('unexpected ' + url);
};
(async () => {
  document.getElementById('profile-id').value = 'pool';
  document.getElementById('base-url').value = 'https://kept.test/v1';
  document.getElementById('model').value = 'kept';
  document.getElementById('api-key-env').value = 'KEPT_KEY';
  document.getElementById('temperature').value = '0.3';
  document.getElementById('max-tokens').value = '99';
  document.getElementById('provider-timeout').value = '12';
  document.getElementById('max-concurrency').value = '3';
  document.getElementById('max-retries').value = '1';
  document.getElementById('api-key-paste').value = 'kept-secret';
  await loadModelProfile();
  // Another provider's profile is refused without touching the form.
  assert.equal(value('base-url'), 'https://kept.test/v1');
  assert.equal(value('model'), 'kept');
  assert.equal(value('api-key-env'), 'KEPT_KEY');
  assert.equal(value('temperature'), '0.3');
  assert.equal(value('max-tokens'), '99');
  assert.equal(value('provider-timeout'), '12');
  assert.equal(value('max-concurrency'), '3');
  assert.equal(value('max-retries'), '1');
  assert.equal(value('api-key-paste'), 'kept-secret');
  assert.match(document.getElementById('model-output').textContent, /only openai-compatible/);

  document.getElementById('profile-id').value = 'missing';
  await loadModelProfile();
  assert.match(document.getElementById('model-output').textContent, /has not been saved/);
  console.log('ok');
})().catch(error => { console.error(error); process.exit(1); });
"""


def test_loading_another_provider_leaves_the_form_and_an_unknown_id_hints() -> None:
    _run(REFUSALS)


def test_the_readme_documents_the_operational_fields_and_the_load() -> None:
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    section = text.split("## 1. Models", 1)[1].split("\n## ", 1)[0]
    assert "Max concurrency" in section
    assert "Max retries" in section
    assert "Load saved profile" in section
    assert "local profile store" in section


def test_the_architecture_ui_line_names_profile_load_and_the_operational_fields() -> None:
    page = ROOT / "docs" / "GENESIS_Architecture.md"
    if not page.exists():
        pytest.skip("docs/ is private and absent from this checkout")
    line = next(
        line
        for line in page.read_text(encoding="utf-8").splitlines()
        if line.startswith("Models (profile")
    )
    assert "load" in line
    assert "max_concurrency" in line
    assert "max_retries" in line


def test_the_pilot_page_marks_finding_10_settled_by_88() -> None:
    page = ROOT / "docs" / "findings" / "2026-11-28-gemini-pilot.md"
    if not page.exists():
        pytest.skip("docs/ is private and absent from this checkout")
    finding = page.read_text(encoding="utf-8").split("### 10.", 1)[1].split("\n## ", 1)[0]
    assert "settled by #88" in finding
    assert "environment variable" in finding
    assert "local" in finding and "profile store" in finding
