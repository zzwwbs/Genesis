"""The three wording follow-ups the provider-robustness review (#96) deferred.

The README's structured-output paragraph did not say the automatic schema
request needs an ``openai-compatible`` profile; the portal's Max retries label
described the field differently from the README; and a coded refusal the portal
showed carried its ``UPPER_SNAKE:`` prefix twice. The page tests drive the real
``request()`` with ``fetch`` stubbed, so no server or provider is called.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
UI = ROOT / "src" / "genesis" / "static" / "ui.html"
README = ROOT / "README.md"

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
global.confirm = () => true;
const html = fs.readFileSync(process.argv[2], 'utf8');
const calls = [];
const answer = (status, body, contentType = 'application/json', statusText = '') => ({
  ok: status >= 200 && status < 300, status, statusText,
  headers: {get: () => contentType}, text: async () => body,
});
const ok = (body) => answer(200, JSON.stringify(body));
// The page reads four endpoints as it loads; answer those so the tests can
// reach the one under test.
const pageRespond = async (url) => {
  if (url === '/system/durability') return ok({durability:'durable'});
  if (url === '/llm/profiles') return ok({items: []});
  if (url === '/elicitation/workflows/three-layer-study') return ok({stages: []});
  if (url === '/runs') return ok([]);
  throw new Error('unexpected fetch ' + url);
};
let respond = pageRespond;
// Answer the page's own request() at fetch, as it does in the browser, so the
// formatting that builds a thrown message is the code under test.
global.fetch = async (url, options = {}) => {
  calls.push({url, options});
  return respond(url, options);
};
vm.runInThisContext(html.match(/<script>([\s\S]*?)<\/script>/)[1]);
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


def _error_body(code: str, message: str) -> str:
    return json.dumps({"error": {"code": code, "message": message}})


def test_the_readme_says_the_automatic_schema_request_needs_an_openai_compatible_profile() -> None:
    text = README.read_text(encoding="utf-8")
    section = text.split("## 1. Configure an OpenAI-compatible model", 1)[1].split("\n## ", 1)[0]
    paragraph = next(
        line
        for line in section.splitlines()
        if line.startswith("A package model may declare `capabilities: [structured-output]`")
    )
    assert "openai-compatible" in paragraph


def test_the_max_retries_label_counts_retries_after_the_first_request() -> None:
    page = UI.read_text(encoding="utf-8")
    label = re.search(r"<label>([^<]*)<input id=\"max-retries\"", page)
    assert label, "the Max retries field must keep its label wrapping"
    text = label.group(1)
    assert "after the first request" in text
    assert "attempts after a provider error" not in text
    assert "empty resets the server default of 3" in text


def test_a_coded_refusal_keeps_its_code_exactly_once() -> None:
    _run(
        r"""
const refusal = JSON.stringify({error:{code:'MAX_CONCURRENCY',
  message:'MAX_CONCURRENCY: max_concurrency must be an integer between 1 and 64'}});
respond = async (url, options = {}) =>
  url === '/llm/profiles' && options.method === 'POST' ? answer(422, refusal) : pageRespond(url);
(async () => {
  try {
    await request('/llm/profiles', {method:'POST', body:'{}'});
    assert.fail('a 422 refusal must be thrown');
  } catch (error) {
    assert.equal(error.message,
      'MAX_CONCURRENCY: max_concurrency must be an integer between 1 and 64');
  }
  console.log('ok');
})().catch(error => { console.error(error); process.exit(1); });
"""
    )


def test_saving_a_max_concurrency_refusal_shows_the_code_once() -> None:
    _run(
        r"""
const refusal = JSON.stringify({error:{code:'MAX_CONCURRENCY',
  message:'MAX_CONCURRENCY: max_concurrency must be an integer between 1 and 64'}});
respond = async (url, options = {}) =>
  url === '/llm/profiles' && options.method === 'POST' ? answer(422, refusal) : pageRespond(url);
(async () => {
  document.getElementById('profile-id').value = 'openai-default';
  document.getElementById('base-url').value = 'https://api.openai.com/v1';
  document.getElementById('model').value = 'gpt-4o-mini';
  document.getElementById('api-key-env').value = 'OPENAI_API_KEY';
  document.getElementById('provider-timeout').value = '180';
  document.getElementById('max-concurrency').value = '65';
  await saveModelProfile();
  const posts = calls.filter(c => c.url === '/llm/profiles' && c.options.method === 'POST');
  assert.equal(posts.length, 1);
  const shown = document.getElementById('model-output').textContent;
  assert.equal((shown.match(/MAX_CONCURRENCY:/g) || []).length, 1, shown);
  assert.equal(shown, 'MAX_CONCURRENCY: max_concurrency must be an integer between 1 and 64');
  console.log('ok');
})().catch(error => { console.error(error); process.exit(1); });
"""
    )


def test_a_refusal_without_the_code_prefix_still_gets_it() -> None:
    _run(
        r"""
respond = async (url) =>
  url === '/llm/profiles/missing'
    ? answer(404, JSON.stringify({error:{code:'NOT_FOUND', message:'resource not found'}}),
        'application/json', 'Not Found')
    : pageRespond(url);
(async () => {
  try {
    await request('/llm/profiles/missing');
    assert.fail('a 404 refusal must be thrown');
  } catch (error) {
    assert.equal(error.message, 'NOT_FOUND: resource not found');
  }
  console.log('ok');
})().catch(error => { console.error(error); process.exit(1); });
"""
    )


def test_a_non_json_or_uncoded_error_body_is_thrown_as_before() -> None:
    _run(
        r"""
const refusals = [
  answer(500, 'boom', 'text/plain', 'Internal Server Error'),
  answer(500, JSON.stringify({detail:'nope'}), 'application/json', 'Internal Server Error'),
];
respond = async (url) => (url === '/runs' ? refusals.shift() : pageRespond(url));
(async () => {
  try {
    await request('/runs');
    assert.fail('a 500 refusal must be thrown');
  } catch (error) {
    assert.equal(error.message, 'boom');
  }
  try {
    await request('/runs');
    assert.fail('a 500 refusal must be thrown');
  } catch (error) {
    assert.equal(error.message, 'Internal Server Error');
  }
  console.log('ok');
})().catch(error => { console.error(error); process.exit(1); });
"""
    )
