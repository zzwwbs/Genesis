"""Issue #373: the portal changes a session's mode and shows each change.

The tests reach the slice only through the entry points the Issue names:

- in ``src/genesis/static/ui.html``: ``renderElicitation`` (the header chip, the
  footer's ``mode-agent-btn`` and ``mode-guided-btn``, the Code tab and the
  transcript), the two buttons' click handlers, which reach the mode route
  through ``prepareElicitationMutation`` and ``performElicitationAction`` with
  ``request`` replaced by a recorder, ``viewElicitationStage`` (the
  stage-history transcript) and ``approveElicitation``;
- ``GenesisService.get_elicitation``'s turns and their ``created_at``
  (criterion 11), and ``change_elicitation_mode``,
  ``record_elicitation_statement`` and ``POST /elicitation/sessions/{id}/mode``
  through the FastAPI ``TestClient`` (criterion 12);
- ``docs/GENESIS_Architecture.md`` §5.1 and §7, read as text (criterion 13).

The page's script runs under Node's ``vm`` with the fake DOM of
``tests/test_agent_session_portal_review.py``, extended so a step can press a
button (its ``onclick`` attribute, property or click listener), script the
answers of ``prompt()`` and ``confirm()`` and record their messages, record
each request's headers, and answer a request with a refusal. A footer button is
displayed when it carries ``action-visible`` (the page's CSS hides every footer
button without it) and is not hidden. Every ``innerHTML`` assignment is logged.

No test opens a network connection or calls a real provider: the service runs
offline with a scripted provider and ``GENESIS_INTENT_CHECK=0``. The tests skip
when ``node`` is not on ``PATH``.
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
from tests.private_documents import read_private
from tests.test_agent_edits_through_session import (
    AGENT,
    RESEARCHER,
    _start_guided,
    _store_bytes,
    _stored,
    service,  # noqa: F401  (the offline service fixture)
)
from tests.test_agent_session_routes_and_portal import GUIDED_TURN_KEYS, GUIDED_VIEW_KEYS

REPO = Path(__file__).resolve().parent.parent
UI = REPO / "src" / "genesis" / "static" / "ui.html"
ARCHITECTURE = REPO / "docs" / "GENESIS_Architecture.md"
BASE_URL = "http://127.0.0.1"

AGENT_BTN = "mode-agent-btn"
GUIDED_BTN = "mode-guided-btn"
ACTION_BUTTONS = {
    "submit_message": "send-answer-btn",
    "draft": "draft-btn",
    "preview": "preview-btn",
    "approve": "approve-btn",
    "revise": "revise-btn",
    "reopen_stage": "reopen-btn",
    "cancel": "cancel-btn",
}
BUTTONS = [AGENT_BTN, GUIDED_BTN, *ACTION_BUTTONS.values()]

# --- the harness --------------------------------------------------------------------

_HARNESS = r"""

const fs = require('fs'), vm = require('vm');
const html = fs.readFileSync(process.argv[2], 'utf8');
const scenario = JSON.parse(fs.readFileSync(process.argv[3], 'utf8'));
const innerHtmlLog = [];
const created = [];
const statics = [];
const staticById = new Map();

class FakeText {
  constructor(text) { this.nodeType = 3; this.textContent = String(text); this.parentElement = null; }
  remove() { if (this.parentElement) this.parentElement.removeChild(this); }
}
function textOf(node) {
  if (node == null) return '';
  if (node.nodeType === 3) return node.textContent;
  return node.textContent;
}
class FakeElement {
  constructor(tag, id) {
    this.nodeType = 1;
    this.tagName = String(tag).toUpperCase(); this._id = id || '';
    this.children = []; this.style = {}; this.dataset = {}; this.attributes = {};
    this.hidden = false; this.open = false; this.disabled = false; this.checked = false;
    this._text = ''; this._innerHTML = ''; this._value = ''; this.parentElement = null;
    this.type = ''; this.title = '';
    const classes = new Set();
    this._classes = classes;
    this.classList = {
      add: (...names) => names.forEach(name => classes.add(name)),
      remove: (...names) => names.forEach(name => classes.delete(name)),
      toggle: (name, force) => {
        const on = force === undefined ? !classes.has(name) : Boolean(force);
        if (on) classes.add(name); else classes.delete(name);
        return on;
      },
      contains: name => classes.has(name),
    };
  }
  get id() { return this._id; }
  set id(value) { this._id = String(value); }
  get className() { return Array.from(this._classes).join(' '); }
  set className(value) {
    this._classes.clear();
    String(value).split(/\s+/).filter(Boolean).forEach(name => this._classes.add(name));
  }
  get textContent() {
    if (this.children.length) return this.children.map(textOf).join('');
    return this._text;
  }
  set textContent(text) { this._detachAll(); this._text = text == null ? '' : String(text); this._innerHTML = ''; }
  get innerText() { return this.textContent; }
  set innerText(text) { this.textContent = text; }
  get innerHTML() { return this._innerHTML; }
  set innerHTML(text) {
    innerHtmlLog.push({id: this._id, value: String(text)});
    this._detachAll(); this._text = ''; this._innerHTML = String(text);
  }
  set outerHTML(text) { innerHtmlLog.push({id: this._id, value: String(text)}); }
  insertAdjacentHTML(_where, text) { innerHtmlLog.push({id: this._id, value: String(text)}); }
  _detachAll() { this.children.forEach(child => { child.parentElement = null; }); this.children = []; }
  get options() { return this.children.filter(child => child.tagName === 'OPTION'); }
  get value() {
    if (this.tagName !== 'SELECT') return this._value;
    const options = this.options;
    const chosen = options.find(option => option.value === this._value);
    return chosen ? chosen.value : (options.length ? options[0].value : '');
  }
  set value(text) { this._value = text; }
  get selectedIndex() { return this.options.findIndex(option => option.value === this.value); }
  get firstChild() { return this.children[0] || null; }
  get lastChild() { return this.children[this.children.length - 1] || null; }
  get childNodes() { return this.children; }
  get firstElementChild() { return this.children.find(c => c.nodeType === 1) || null; }
  _adopt(child) {
    if (typeof child === 'string') child = new FakeText(child);
    if (child && child.tagName === '#FRAGMENT') {
      const items = child.children.slice(); child.children = [];
      items.forEach(item => this.appendChild(item));
      return null;
    }
    if (child && child.parentElement && child.parentElement !== this) child.parentElement.removeChild(child);
    if (child) child.parentElement = this;
    return child;
  }
  appendChild(child) {
    const adopted = this._adopt(child);
    if (adopted) { this.children = this.children.filter(c => c !== adopted); this.children.push(adopted); }
    return child;
  }
  append(...items) { items.forEach(item => this.appendChild(item)); }
  prepend(...items) {
    items.slice().reverse().forEach(item => {
      const adopted = this._adopt(item);
      if (adopted) this.children.unshift(adopted);
    });
  }
  insertBefore(child, ref) {
    const adopted = this._adopt(child);
    const index = this.children.indexOf(ref);
    if (index < 0) this.children.push(adopted); else this.children.splice(index, 0, adopted);
    return child;
  }
  replaceChildren(...items) { this._detachAll(); this._innerHTML = ''; this._text = ''; this.append(...items); }
  removeChild(child) { this.children = this.children.filter(item => item !== child); child.parentElement = null; return child; }
  remove() { if (this.parentElement) this.parentElement.removeChild(this); }
  setAttribute(name, text) {
    this.attributes[name] = String(text);
    if (name === 'hidden') this.hidden = true;
    if (name === 'id') this._id = String(text);
    if (name === 'class') this.className = text;
    if (name.startsWith('data-')) this.dataset[dataKey(name)] = String(text);
  }
  getAttribute(name) {
    if (name === 'hidden') return this.hidden ? '' : null;
    return this.attributes[name] ?? null;
  }
  hasAttribute(name) { return this.getAttribute(name) !== null; }
  removeAttribute(name) {
    delete this.attributes[name];
    if (name === 'hidden') this.hidden = false;
    if (name.startsWith('data-')) delete this.dataset[dataKey(name)];
  }
  toggleAttribute(name, force) {
    const on = force === undefined ? !this.hasAttribute(name) : Boolean(force);
    if (on) this.setAttribute(name, ''); else this.removeAttribute(name);
    return on;
  }
  addEventListener(type, fn) { (this._listeners = this._listeners || []).push([type, fn]); }
  removeEventListener() {} focus() {} blur() {} click() {}
  scrollIntoView() {} closest() { return null; }
  descendants() {
    const out = [];
    const walk = node => node.children.forEach(child => {
      if (child.nodeType === 1) { out.push(child); walk(child); }
    });
    walk(this);
    return out;
  }
  querySelector(selector) { return this.querySelectorAll(selector)[0] || null; }
  querySelectorAll(selector) { return this.descendants().filter(el => matches(el, selector)); }
}
function dataKey(name) {
  return name.slice(5).replace(/-([a-z])/g, (_, c) => c.toUpperCase());
}
function matches(el, selector) {
  const parts = selector.trim().match(/^([a-zA-Z]*)((?:\.[\w-]+)*)((?:\[[^\]]+\])*)$/);
  if (!parts) return false;
  const [, tag, classPart, attrPart] = parts;
  if (tag && el.tagName !== tag.toUpperCase()) return false;
  for (const name of classPart.split('.').filter(Boolean)) if (!el.classList.contains(name)) return false;
  for (const attr of attrPart.match(/\[[^\]]+\]/g) || []) {
    const m = attr.match(/^\[([\w-]+)(?:=["']?([^"'\]]*)["']?)?\]$/);
    if (!m) return false;
    const [, name, wanted] = m;
    let have = null;
    if (name.startsWith('data-')) have = el.dataset[dataKey(name)] ?? null;
    else have = el.getAttribute(name);
    if (have === null || have === undefined) return false;
    if (wanted !== undefined && have !== wanted) return false;
  }
  return true;
}
function allElements() { return statics.concat(created); }
function queryAll(selector) {
  const out = [];
  for (const one of selector.split(',')) {
    const steps = one.trim().split(/\s+/);
    let scope = null;
    let ok = true;
    for (let i = 0; i < steps.length - 1; i++) {
      const step = steps[i];
      if (!step.startsWith('#')) { ok = false; break; }
      scope = document.getElementById(step.slice(1));
      if (!scope) { ok = false; break; }
    }
    if (!ok) continue;
    const last = steps[steps.length - 1];
    if (last.startsWith('#')) {
      const found = document.getElementById(last.slice(1));
      if (found) out.push(found);
      continue;
    }
    const pool = scope ? scope.descendants() : allElements();
    pool.filter(el => matches(el, last)).forEach(el => { if (!out.includes(el)) out.push(el); });
  }
  return out;
}

// The page's static elements, parsed from the markup outside <script>/<style>.
const markup = html.replace(/<script[\s\S]*?<\/script>/g, '').replace(/<style[\s\S]*?<\/style>/g, '');
const tagPattern = /<([a-zA-Z][\w-]*)((?:\s+[^\s=>\/]+(?:\s*=\s*(?:"[^"]*"|'[^']*'|[^\s>]+))?)*)\s*\/?>([^<]*)/g;
const attrPattern = /([^\s=>\/]+)(?:\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s>]+)))?/g;
let match;
while ((match = tagPattern.exec(markup))) {
  const [, tag, attrs, following] = match;
  const el = new FakeElement(tag);
  let a;
  attrPattern.lastIndex = 0;
  while ((a = attrPattern.exec(attrs))) {
    const name = a[1].toLowerCase();
    const value = a[2] ?? a[3] ?? a[4] ?? '';
    if (name === 'hidden') { el.hidden = true; continue; }
    if (name === 'style') { if (/display\s*:\s*none/.test(value)) el.style.display = 'none'; continue; }
    if (name === 'onclick') { el._onclickSource = value; continue; }
    if (/^on/.test(name)) continue;
    if (name === 'value') { el._value = value; continue; }
    el.setAttribute(name, value);
  }
  if (el.dataset.reviewTab !== undefined || el.tagName === 'BUTTON') el._text = following.trim();
  el._pos = match.index;
  statics.push(el);
  if (el.id && !staticById.has(el.id)) staticById.set(el.id, el);
}

global.document = {
  getElementById(id) {
    if (staticById.has(id)) return staticById.get(id);
    return created.find(el => el.id === id) || null;
  },
  createElement: tag => { const el = new FakeElement(tag); created.push(el); return el; },
  createTextNode: text => new FakeText(text),
  createDocumentFragment: () => new FakeElement('#fragment'),
  querySelectorAll: selector => queryAll(selector),
  querySelector(selector) { return queryAll(selector)[0] || new FakeElement('div'); },
  addEventListener() {},
  body: new FakeElement('body'),
};
global.window = global; global.innerWidth = 1200;
global.addEventListener = () => {};
global.location = {hash: '', search: '', pathname: '/ui'}; global.history = {replaceState() {}};
const prompts = [], confirms = [];
let promptAnswer = null, confirmAnswer = true;
global.confirm = message => { confirms.push(String(message)); return confirmAnswer; };
global.alert = () => {};
global.prompt = (message, fallback) => { prompts.push(String(message)); return promptAnswer; };
global.localStorage = {getItem() { return null; }, setItem() {}, removeItem() {}};
global.fetch = async () => { throw new Error('no network in this test'); };
vm.runInThisContext(html.match(/<script>([\s\S]*?)<\/script>/)[1]);

const requests = [];
let reply = null;
let replyError = null;
global.__record = (url, options) => {
  const body = options && typeof options.body === 'string' ? JSON.parse(options.body) : (options && options.body) || null;
  requests.push({url, method: (options && options.method) || 'GET', body, headers: (options && options.headers) || {}});
  if (/^\/elicitation\/workflows\//.test(url)) return scenario.workflow || {stages: []};
  if (replyError) throw new Error(replyError);
  return reply;
};
vm.runInThisContext(`request = async (url, options = {}) => __record(url, options);`);
vm.runInThisContext(`elicitationWorkflow = ${JSON.stringify(scenario.workflow || {stages: []})};`);

function visible(el) {
  if (!el) return false;
  if (el.hidden) return false;
  if (el.style && el.style.display === 'none') return false;
  if (el.classList.contains('hidden')) return false;
  return true;
}
const footerStart = markup.indexOf('id="elicitation-action-footer"');
const footerEnd = markup.indexOf('</footer>', footerStart);
function inFooter(el) {
  if (statics.includes(el)) return footerStart >= 0 && el._pos > footerStart && el._pos < footerEnd;
  for (let node = el.parentElement; node; node = node.parentElement) {
    if (node.id === 'elicitation-action-footer') return true;
  }
  return false;
}
function displayed(el) {
  // A footer button is display:none unless it carries action-visible (CSS),
  // or an inline display overrides that rule.
  if (!visible(el)) return false;
  return el.classList.contains('action-visible') || Boolean(el.style.display && el.style.display !== 'none');
}
function button(id) {
  const el = document.getElementById(id);
  if (!el) return null;
  return {text: el.textContent.trim(), displayed: displayed(el), in_footer: inFooter(el)};
}
async function click(id) {
  const el = document.getElementById(id);
  if (!el) throw new Error('no element #' + id);
  let result;
  if (typeof el.onclick === 'function') result = el.onclick({target: el, currentTarget: el, preventDefault() {}});
  else if (el._onclickSource) result = vm.runInThisContext(el._onclickSource);
  for (const [type, fn] of el._listeners || []) {
    if (type === 'click') { const r = fn({target: el, currentTarget: el, preventDefault() {}}); if (r && r.then) await r; }
  }
  if (result && result.then) await result;
  for (let i = 0; i < 5; i++) await new Promise(resolve => setTimeout(resolve, 0));
}
function element(id) {
  const el = document.getElementById(id);
  if (!el) return null;
  return {text: el.textContent, visible: visible(el)};
}
function transcript(id) {
  const box = document.getElementById(id);
  if (!box) return [];
  return box.children.filter(c => c.nodeType === 1).map(line => {
    const pick = name => {
      const found = line.descendants().find(el => el.classList.contains(name));
      return found ? found.textContent : null;
    };
    const own = [line].concat(line.descendants());
    const texts = name => own.filter(el => el.classList.contains(name)).map(el => el.textContent);
    return {
      mode_change: own.some(el => el.classList.contains('transcript-mode-change')),
      speakers: texts('transcript-speaker'),
      avatars: texts('transcript-avatar'),
      text: line.textContent,
      avatar: pick('transcript-avatar'),
      speaker: pick('transcript-speaker'),
      bubble: pick('transcript-bubble'),
      meta: pick('transcript-meta'),
    };
  });
}
function boxState(id) {
  const box = document.getElementById(id);
  if (!box) return null;
  const all = box.descendants();
  return {
    mode_change_count: all.filter(el => el.classList.contains('transcript-mode-change')).length,
    empty_shown: box.innerHTML.includes('transcript-empty') || all.some(el => el.classList.contains('transcript-empty')),
  };
}
function snapshot(label, error) {
  const errorBox = document.getElementById('elicitation-error');
  return {
    label,
    error: error || null,
    page_error: errorBox && errorBox.classList.contains('visible')
      ? document.getElementById('elicitation-error-message').textContent : null,
    ids: Object.fromEntries((scenario.ids || []).map(id => [id, element(id)])),
    tabs: queryAll('.review-tab').map(el => ({
      tab: el.dataset.reviewTab ?? null, label: el.textContent.trim(), visible: visible(el),
      active: el.classList.contains('active'),
    })),
    transcript: transcript('elicitation-transcript'),
    transcript_box: boxState('elicitation-transcript'),
    history_box: boxState('stage-history-transcript'),
    buttons: Object.fromEntries((scenario.buttons || []).map(id => [id, button(id)])),
    history: transcript('stage-history-transcript'),
    all_text: statics.map(el => el.textContent).join('\n'),
  };
}

(async () => {
  const steps = [];
  for (const step of scenario.steps) {
    const logStart = innerHtmlLog.length;
    let error = null;
    if ('prompt' in step) promptAnswer = step.prompt;
    if ('confirm' in step) confirmAnswer = step.confirm;
    if ('reply' in step) reply = step.reply;
    replyError = step.reply_error || null;
    const promptStart = prompts.length, confirmStart = confirms.length, requestStart = requests.length;
    try {
      if (step.op === 'render') {
        vm.runInThisContext(`elicitationSessionId = ${JSON.stringify(step.session.session_id)};`);
        if (!('reply' in step)) reply = step.session;
        renderElicitation(step.session);
      } else if (step.op === 'click') {
        await click(step.id);
      } else if (step.op === 'tab') {
        showElicitationTab(step.tab);
      } else if (step.op === 'history') {
        viewElicitationStage(step.stage);
      } else if (step.op === 'tick') {
        queryAll('#intent-findings .intent-ack').forEach(box => { box.checked = true; });
      } else if (step.op === 'approve') {
        await approveElicitation();
      }
    } catch (e) { error = String(e && e.stack || e); }
    const shot = snapshot(step.op + (step.tab ? ':' + step.tab : '') + (step.id ? ':' + step.id : ''), error);
    shot.inner_html = innerHtmlLog.slice(logStart);
    shot.prompts = prompts.slice(promptStart);
    shot.confirms = confirms.slice(confirmStart);
    shot.requests = requests.slice(requestStart);
    steps.push(shot);
  }
  process.stdout.write(JSON.stringify({steps, requests}));
})().catch(e => { process.stderr.write(String(e && e.stack || e)); process.exit(2); });
"""  # noqa: E501  (JavaScript run by Node, kept as written)


def _run(
    steps: list[dict[str, Any]],
    tmp_path: Path,
    *,
    workflow: dict[str, Any] | None = None,
) -> dict[str, Any]:
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is required for UI handler tests")
    scenario = {
        "steps": steps,
        "ids": ["workspace-session-mode"],
        "buttons": BUTTONS,
        "workflow": workflow or _WORKFLOW,
    }
    path = tmp_path / "scenario.json"
    path.write_text(json.dumps(scenario), encoding="utf-8")
    result = subprocess.run(
        [node, "-", str(UI), str(path)],
        input=_HARNESS,
        text=True,
        capture_output=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    report: dict[str, Any] = json.loads(result.stdout)
    for shot in report["steps"]:
        assert shot["error"] is None, shot["error"]
    return report


# --- session views ------------------------------------------------------------------

_WORKFLOW = {
    "stages": [
        {"id": "openness", "title": "Openness", "owned_paths": ["/openness"]},
        {"id": "theory", "title": "Theory", "owned_paths": ["/theory"]},
    ]
}

T1 = "2026-12-13T10:00:01.000000+00:00"
T2 = "2026-12-13T10:00:03.000000+00:00"
T3 = "2026-12-13T10:00:05.000000+00:00"
BETWEEN_1_2 = "2026-12-13T10:00:02.000000+00:00"
BETWEEN_1_2_LATER = "2026-12-13T10:00:02.500000+00:00"
AFTER_ALL = "2026-12-13T10:00:09.000000+00:00"
BEFORE_ALL = "2026-12-13T09:00:00.000000+00:00"
MODE_AGENT = "bot-17"
REQUESTER = "dr-lee"


def _turn(turn_id: int, answer: str, stage_id: str = "openness", **extra: Any) -> dict[str, Any]:
    turn = {
        "id": turn_id,
        "stage_id": stage_id,
        "question": f"Question {turn_id}?",
        "answer": answer,
        "response_mode": "free_form",
        "provider": None,
        "model": None,
        "recorded_by": None,
    }
    turn.update(extra)
    return turn


def _change(
    to: str, at: str, stage_id: str = "openness", agent_id: str = MODE_AGENT, **extra: Any
) -> dict[str, Any]:
    entry = {
        "from": "guided" if to == "agent" else "agent",
        "to": to,
        "agent_id": agent_id,
        "requested_by": REQUESTER,
        "stage_id": stage_id,
        "at": at,
    }
    entry.update(extra)
    return entry


def _session(
    *,
    mode: str | None = "guided",
    agent_id: str | None = None,
    researcher_id: str = REQUESTER,
    status: str = "clarifying",
    turns: list[dict[str, Any]] | None = None,
    mode_changes: list[dict[str, Any]] | None = None,
    current_stage: str = "openness",
    stages: dict[str, Any] | None = None,
    allowed_actions: list[str] | None = None,
    version: int = 4,
) -> dict[str, Any]:
    """A view shaped as ``get_elicitation`` returns it."""
    view: dict[str, Any] = {
        "session_id": "session-1",
        "specification_id": "portal-study",
        "workflow_id": "three-layer-study",
        "model_profile_id": "assistant",
        "researcher_id": researcher_id,
        "mode": mode,
        "agent_id": agent_id,
        "current_stage": current_stage,
        "status": status,
        "base_specification_version": version,
        "current_question": "What happens next?",
        "current_suggestions": [],
        "clarification": {
            "turns_used": 1,
            "turns_remaining": 5,
            "max_turns": 6,
            "limit_reached": False,
            "deferred_questions": [],
            "required_decisions": 1,
            "covered_decisions": 1,
            "remaining_decisions": [],
        },
        "stages": stages
        or {current_stage: {"id": current_stage, "status": status, "turn_count": 1}},
        "turns": turns if turns is not None else [_turn(3, "Score each phase.")],
        "invalidations": [],
        "pending_preview": None,
        "pending_proposed_by": None,
        "last_assistant_attempts": [],
        "allowed_actions": (
            allowed_actions
            if allowed_actions is not None
            else ([] if status in {"completed", "cancelled"} else ["submit_message", "cancel"])
        ),
        "editable_sections": {},
        "mode_changes": mode_changes if mode_changes is not None else [],
    }
    if mode is None:
        del view["mode"]
        del view["agent_id"]
    return view


def _agent_session(**extra: Any) -> dict[str, Any]:
    fields: dict[str, Any] = {
        "mode": "agent",
        "agent_id": MODE_AGENT,
        "mode_changes": [_change("agent", BETWEEN_1_2)],
    }
    fields.update(extra)
    return _session(**fields)


def _history_session(**extra: Any) -> dict[str, Any]:
    """A session at theory whose openness stage is approved and viewable."""
    stages = {
        "openness": {"id": "openness", "status": "approved", "turn_count": 3},
        "theory": {"id": "theory", "status": "clarifying", "turn_count": 0},
    }
    fields: dict[str, Any] = {"current_stage": "theory", "stages": stages}
    fields.update(extra)
    return _session(**fields)


def _render(session: dict[str, Any], **extra: Any) -> dict[str, Any]:
    return {"op": "render", "session": session, **extra}


def _click(button: str, **extra: Any) -> dict[str, Any]:
    return {"op": "click", "id": button, **extra}


def _history(stage: str = "openness") -> dict[str, Any]:
    return {"op": "history", "stage": stage}


def _posts(shot: dict[str, Any]) -> list[dict[str, Any]]:
    return [item for item in shot["requests"] if item["method"] == "POST"]


def _idempotency_key(item: dict[str, Any]) -> Any:
    keys = [value for name, value in item["headers"].items() if name.lower() == "idempotency-key"]
    assert len(keys) == 1, item["headers"]
    return keys[0]


def _displayed(shot: dict[str, Any], button: str) -> bool:
    found = shot["buttons"][button]
    assert found is not None, f"the page has no #{button}"
    return bool(found["displayed"])


def _chip(shot: dict[str, Any]) -> str:
    chip = shot["ids"]["workspace-session-mode"]
    assert chip is not None, "the page has no workspace-session-mode element"
    return str(chip["text"])


def _code_tab(shot: dict[str, Any]) -> dict[str, Any]:
    found = [tab for tab in shot["tabs"] if tab["tab"] == "code"]
    assert len(found) == 1, shot["tabs"]
    return found[0]


def _assert_agent_chip(shot: dict[str, Any], agent: str) -> None:
    text = _chip(shot)
    assert agent in text, text
    assert "agent" in text.replace(agent, "").lower(), text


# --- 1. Offering the change ---------------------------------------------------------

OPEN_GUIDED = [
    pytest.param(_session(), id="guided-clarifying"),
    pytest.param(_session(mode=None), id="no-mode-key"),
    pytest.param(
        _session(status="awaiting_approval", allowed_actions=["approve", "revise", "cancel"]),
        id="guided-awaiting-approval",
    ),
    pytest.param(
        _session(mode_changes=[_change("agent", T1), _change("guided", T2)]),
        id="guided-after-a-return",
    ),
]


def test_buttons_live_in_the_footer_with_their_labels(tmp_path: Path) -> None:
    shot = _run([_render(_session())], tmp_path)["steps"][0]
    agent = shot["buttons"][AGENT_BTN]
    guided = shot["buttons"][GUIDED_BTN]
    assert agent is not None, f"the page has no #{AGENT_BTN}"
    assert guided is not None, f"the page has no #{GUIDED_BTN}"
    assert agent["text"] == "Continue in agent mode"
    assert guided["text"] == "Return to guided"
    assert agent["in_footer"] and guided["in_footer"]


@pytest.mark.parametrize("view", OPEN_GUIDED)
def test_open_guided_session_offers_only_continue_in_agent_mode(
    tmp_path: Path, view: dict[str, Any]
) -> None:
    shot = _run([_render(view)], tmp_path)["steps"][0]
    assert _displayed(shot, AGENT_BTN)
    assert not _displayed(shot, GUIDED_BTN)


@pytest.mark.parametrize("status", ["clarifying", "awaiting_approval"])
def test_open_agent_session_offers_only_return_to_guided(tmp_path: Path, status: str) -> None:
    shot = _run([_render(_agent_session(status=status))], tmp_path)["steps"][0]
    assert _displayed(shot, GUIDED_BTN)
    assert not _displayed(shot, AGENT_BTN)


@pytest.mark.parametrize("status", ["completed", "cancelled"])
@pytest.mark.parametrize("mode", ["guided", "agent", None], ids=["guided", "agent", "no-mode"])
def test_closed_session_offers_neither_change(
    tmp_path: Path, status: str, mode: str | None
) -> None:
    view = _session(mode=mode, agent_id=MODE_AGENT if mode == "agent" else None, status=status)
    # A first render of an open session shows a button; the closed one must hide it.
    opener = _agent_session() if mode == "agent" else _session()
    report = _run([_render(opener), _render(view)], tmp_path)
    shot = report["steps"][1]
    assert not _displayed(shot, AGENT_BTN)
    assert not _displayed(shot, GUIDED_BTN)


def test_successive_renders_leave_only_the_right_button(tmp_path: Path) -> None:
    report = _run(
        [
            _render(_session()),
            _render(_agent_session()),
            _render(_session(mode_changes=[_change("agent", T1), _change("guided", T2)])),
            _render(_agent_session()),
        ],
        tmp_path,
    )
    expected = [(True, False), (False, True), (True, False), (False, True)]
    seen = [(_displayed(shot, AGENT_BTN), _displayed(shot, GUIDED_BTN)) for shot in report["steps"]]
    assert seen == expected


def test_the_mode_buttons_leave_the_allowed_action_buttons_as_today(tmp_path: Path) -> None:
    """A pin: the footer's other buttons still follow ``allowed_actions`` alone."""
    view = _session(status="awaiting_approval", allowed_actions=["approve", "revise", "cancel"])
    shot = _run([_render(view)], tmp_path)["steps"][0]
    shown = {action for action, button in ACTION_BUTTONS.items() if _displayed(shot, button)}
    assert shown == {"approve", "revise", "cancel"}


# --- 2. Continue in agent mode ------------------------------------------------------


def test_continue_in_agent_mode_asks_once_and_posts_the_trimmed_agent_id(
    tmp_path: Path,
) -> None:
    reply = _agent_session(agent_id="agent-x", version=5)
    report = _run(
        [_render(_session()), _click(AGENT_BTN, prompt=" agent-x ", reply=reply)], tmp_path
    )
    shot = report["steps"][1]
    assert shot["page_error"] is None, shot["page_error"]
    assert len(shot["prompts"]) == 1, shot["prompts"]
    posts = _posts(shot)
    assert len(posts) == 1, posts
    assert posts[0]["url"] == "/elicitation/sessions/session-1/mode"
    assert posts[0]["body"] == {
        "mode": "agent",
        "requested_by": REQUESTER,
        "agent_id": "agent-x",
        "expected_version": 4,
    }
    key = _idempotency_key(posts[0])
    assert isinstance(key, str) and key.strip()


def test_continue_in_agent_mode_names_the_views_own_researcher(tmp_path: Path) -> None:
    report = _run(
        [
            _render(_session(researcher_id="researcher", version=11)),
            _click(AGENT_BTN, prompt="agent-x", reply=_agent_session(agent_id="agent-x")),
        ],
        tmp_path,
    )
    posts = _posts(report["steps"][1])
    assert len(posts) == 1, posts
    assert posts[0]["body"]["requested_by"] == "researcher"
    assert posts[0]["body"]["expected_version"] == 11


@pytest.mark.parametrize("answer", [None, "", "   "], ids=["cancelled", "empty", "blank"])
def test_continue_in_agent_mode_sends_nothing_without_an_agent_id(
    tmp_path: Path, answer: str | None
) -> None:
    report = _run([_render(_session()), _click(AGENT_BTN, prompt=answer)], tmp_path)
    shot = report["steps"][1]
    assert len(shot["prompts"]) == 1, shot["prompts"]
    assert _posts(shot) == []
    assert _chip(shot).strip() == "Guided"


# --- 3. Return to guided ------------------------------------------------------------


def test_return_to_guided_confirms_and_posts_without_an_agent_id(tmp_path: Path) -> None:
    reply = _session(
        version=6, mode_changes=[_change("agent", BETWEEN_1_2), _change("guided", AFTER_ALL)]
    )
    report = _run(
        [_render(_agent_session(version=5)), _click(GUIDED_BTN, confirm=True, reply=reply)],
        tmp_path,
    )
    shot = report["steps"][1]
    assert shot["page_error"] is None, shot["page_error"]
    assert len(shot["confirms"]) == 1, shot["confirms"]
    message = shot["confirms"][0].lower()
    # The confirmation states what the return does: the pending review is
    # cleared, the agent can no longer write, and the session stays one session.
    assert "review" in message, message
    assert "agent" in message, message
    assert "session" in message, message
    posts = _posts(shot)
    assert len(posts) == 1, posts
    assert posts[0]["url"] == "/elicitation/sessions/session-1/mode"
    assert posts[0]["body"] == {
        "mode": "guided",
        "requested_by": REQUESTER,
        "expected_version": 5,
    }
    key = _idempotency_key(posts[0])
    assert isinstance(key, str) and key.strip()


def test_return_to_guided_declined_sends_nothing(tmp_path: Path) -> None:
    report = _run([_render(_agent_session()), _click(GUIDED_BTN, confirm=False)], tmp_path)
    shot = report["steps"][1]
    assert len(shot["confirms"]) == 1, shot["confirms"]
    assert _posts(shot) == []
    _assert_agent_chip(shot, MODE_AGENT)


# --- 4. The reply and a refusal -----------------------------------------------------


def test_reply_to_continue_in_agent_mode_is_rendered(tmp_path: Path) -> None:
    reply = _agent_session(agent_id="agent-new", version=5)
    report = _run(
        [_render(_session()), _click(AGENT_BTN, prompt="agent-new", reply=reply)], tmp_path
    )
    shot = report["steps"][1]
    _assert_agent_chip(shot, "agent-new")
    assert _code_tab(shot)["visible"]
    assert _displayed(shot, GUIDED_BTN)
    assert not _displayed(shot, AGENT_BTN)


def test_reply_to_return_to_guided_is_rendered(tmp_path: Path) -> None:
    reply = _session(
        version=6, mode_changes=[_change("agent", BETWEEN_1_2), _change("guided", AFTER_ALL)]
    )
    report = _run(
        [
            _render(_agent_session(version=5)),
            {"op": "tab", "tab": "code"},
            _click(GUIDED_BTN, confirm=True, reply=reply),
        ],
        tmp_path,
    )
    assert _code_tab(report["steps"][1])["active"], "the Code tab was not selected first"
    shot = report["steps"][2]
    assert _chip(shot).strip() == "Guided"
    assert MODE_AGENT not in _chip(shot)
    code = _code_tab(shot)
    assert not code["visible"]
    assert not code["active"]
    assert not _displayed(shot, GUIDED_BTN)
    assert _displayed(shot, AGENT_BTN)


REFUSAL = (
    "VALIDATION_ERROR: agent_id must differ from researcher_id, "
    "'assistant' and the session's model_profile_id"
)


def test_refusal_is_shown_and_the_view_is_kept(tmp_path: Path) -> None:
    report = _run(
        [_render(_session()), _click(AGENT_BTN, prompt=REQUESTER, reply_error=REFUSAL)],
        tmp_path,
    )
    before, after = report["steps"]
    assert len(_posts(after)) == 1
    assert after["page_error"] is not None and REFUSAL in after["page_error"]
    assert _chip(after).strip() == "Guided"
    assert _displayed(after, AGENT_BTN) and not _displayed(after, GUIDED_BTN)
    assert not _code_tab(after)["visible"]
    assert after["transcript"] == before["transcript"]


def test_refused_return_keeps_the_agent_view(tmp_path: Path) -> None:
    refusal = "ELICITATION_STATE_CONFLICT: the session changed"
    report = _run(
        [_render(_agent_session()), _click(GUIDED_BTN, confirm=True, reply_error=refusal)],
        tmp_path,
    )
    after = report["steps"][1]
    assert after["page_error"] is not None and refusal in after["page_error"]
    _assert_agent_chip(after, MODE_AGENT)
    assert _code_tab(after)["visible"]
    assert _displayed(after, GUIDED_BTN) and not _displayed(after, AGENT_BTN)


# --- 5 and 6. The transcript --------------------------------------------------------


def _mode_lines(lines: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [line for line in lines if line["mode_change"]]


def _order(lines: list[dict[str, Any]], changes: list[dict[str, Any]]) -> list[str]:
    """The researcher's turns by answer and each change line by its ``at``."""
    out: list[str] = []
    for line in lines:
        if line["mode_change"]:
            found = [entry["at"] for entry in changes if entry["at"] in line["text"]]
            assert len(found) == 1, (line, changes)
            out.append(f"change@{found[0]}")
        elif line["speaker"] == "You":
            out.append(str(line["bubble"]))
    return out


def _assert_change_line(line: dict[str, Any], entry: dict[str, Any]) -> None:
    text = line["text"]
    for key in ("agent_id", "requested_by", "at"):
        assert entry[key] in text, (key, text)
    rest = text
    for key in ("agent_id", "requested_by", "at"):
        rest = rest.replace(entry[key], "")
    assert ("agent" if entry["to"] == "agent" else "guided") in rest.lower(), text
    assert "Mode" in text, text
    assert not set(line["speakers"]) & {"You", "Assistant"}, line
    assert not set(line["avatars"]) & {"You", "AI", "Assistant"}, line


def _transcript_of(report: dict[str, Any], where: str) -> list[dict[str, Any]]:
    shot = report["steps"][-1]
    return list(shot["transcript"] if where == "active" else shot["history"])


def _transcript_run(
    tmp_path: Path, where: str, turns: list[dict[str, Any]], changes: list[dict[str, Any]]
) -> dict[str, Any]:
    if where == "active":
        return _run([_render(_session(turns=turns, mode_changes=changes))], tmp_path)
    view = _history_session(turns=turns, mode_changes=changes)
    return _run([_render(view), _history()], tmp_path)


WHERE = ["active", "history"]


@pytest.mark.parametrize("where", WHERE)
def test_each_change_of_the_shown_stage_is_one_line_with_its_fields(
    tmp_path: Path, where: str
) -> None:
    to_agent = _change("agent", BETWEEN_1_2)
    to_guided = _change("guided", AFTER_ALL, agent_id="bot-99", requested_by="dr-park")
    elsewhere = [
        _change("agent", BETWEEN_1_2_LATER, stage_id="domain", agent_id="bot-elsewhere"),
    ]
    turns = [_turn(1, "First.", created_at=T1), _turn(2, "Second.", created_at=T2)]
    report = _transcript_run(tmp_path, where, turns, [to_agent, *elsewhere, to_guided])
    shot = report["steps"][-1]
    box = shot["transcript_box"] if where == "active" else shot["history_box"]
    assert box["mode_change_count"] == 2, box
    lines = _mode_lines(_transcript_of(report, where))
    assert len(lines) == 2, lines
    _assert_change_line(lines[0], to_agent)
    _assert_change_line(lines[1], to_guided)
    assert "bot-elsewhere" not in "".join(line["text"] for line in _transcript_of(report, where))


@pytest.mark.parametrize("where", WHERE)
def test_a_change_sits_between_the_turns_around_it(tmp_path: Path, where: str) -> None:
    turns = [
        _turn(1, "First.", created_at=T1),
        _turn(2, "Second.", created_at=T2),
        _turn(3, "Third.", created_at=T3),
    ]
    changes = [_change("agent", BETWEEN_1_2)]
    report = _transcript_run(tmp_path, where, turns, changes)
    assert _order(_transcript_of(report, where), changes) == [
        "First.",
        f"change@{BETWEEN_1_2}",
        "Second.",
        "Third.",
    ]


@pytest.mark.parametrize("where", WHERE)
def test_a_change_later_than_every_turn_comes_last(tmp_path: Path, where: str) -> None:
    turns = [_turn(1, "First.", created_at=T1), _turn(2, "Second.", created_at=T2)]
    changes = [_change("agent", AFTER_ALL)]
    report = _transcript_run(tmp_path, where, turns, changes)
    assert _order(_transcript_of(report, where), changes) == [
        "First.",
        "Second.",
        f"change@{AFTER_ALL}",
    ]


@pytest.mark.parametrize("where", WHERE)
def test_two_changes_of_one_stage_keep_their_recorded_order(tmp_path: Path, where: str) -> None:
    turns = [_turn(1, "First.", created_at=T1), _turn(2, "Second.", created_at=T2)]
    changes = [
        _change("agent", BETWEEN_1_2),
        _change("guided", BETWEEN_1_2_LATER, agent_id="bot-99"),
    ]
    report = _transcript_run(tmp_path, where, turns, changes)
    assert _order(_transcript_of(report, where), changes) == [
        "First.",
        f"change@{BETWEEN_1_2}",
        f"change@{BETWEEN_1_2_LATER}",
        "Second.",
    ]


@pytest.mark.parametrize("where", WHERE)
def test_a_change_at_the_same_time_as_a_turn_follows_it(tmp_path: Path, where: str) -> None:
    turns = [_turn(1, "First.", created_at=T1), _turn(2, "Second.", created_at=T2)]
    changes = [_change("agent", T1)]
    report = _transcript_run(tmp_path, where, turns, changes)
    assert _order(_transcript_of(report, where), changes) == [
        "First.",
        f"change@{T1}",
        "Second.",
    ]


@pytest.mark.parametrize("where", WHERE)
def test_a_turn_without_created_at_comes_before_every_change(tmp_path: Path, where: str) -> None:
    turns = [_turn(1, "Older."), _turn(2, "Second.", created_at=T2)]
    changes = [_change("agent", BEFORE_ALL)]
    report = _transcript_run(tmp_path, where, turns, changes)
    assert _order(_transcript_of(report, where), changes) == [
        "Older.",
        f"change@{BEFORE_ALL}",
        "Second.",
    ]


# --- 7. The empty transcript --------------------------------------------------------


def test_a_change_at_the_start_of_a_stage_replaces_the_empty_message(tmp_path: Path) -> None:
    changes = [_change("guided", T1)]
    report = _run([_render(_session(turns=[], mode_changes=changes))], tmp_path)
    shot = report["steps"][0]
    assert shot["transcript_box"]["mode_change_count"] == 1
    assert not shot["transcript_box"]["empty_shown"]
    lines = _mode_lines(shot["transcript"])
    assert len(lines) == 1
    _assert_change_line(lines[0], changes[0])


def test_a_change_of_another_stage_leaves_the_empty_message(tmp_path: Path) -> None:
    """A pin: an empty stage whose only change is elsewhere reads as today."""
    changes = [_change("agent", T1, stage_id="theory")]
    shot = _run([_render(_session(turns=[], mode_changes=changes))], tmp_path)["steps"][0]
    assert shot["transcript_box"]["empty_shown"]
    assert shot["transcript_box"]["mode_change_count"] == 0


def test_an_empty_stage_without_changes_shows_the_empty_message(tmp_path: Path) -> None:
    """A pin: no turns and no change read as today."""
    shot = _run([_render(_session(turns=[]))], tmp_path)["steps"][0]
    assert shot["transcript_box"]["empty_shown"]
    assert shot["transcript_box"]["mode_change_count"] == 0


# --- 8. A session that never changed mode -------------------------------------------


def _as_today(turns: list[dict[str, Any]]) -> list[dict[str, Any]]:
    expected = []
    for turn in turns:
        expected.append(
            {
                "avatar": "AI",
                "speaker": "Assistant",
                "bubble": turn["question"],
                "meta": f"turn {turn['id']}",
            }
        )
        expected.append(
            {
                "avatar": "You",
                "speaker": "You",
                "bubble": turn["answer"],
                "meta": f"free form · turn {turn['id']}",
            }
        )
    return expected


def _shape(lines: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [{key: line[key] for key in ("avatar", "speaker", "bubble", "meta")} for line in lines]


@pytest.mark.parametrize("changes", ["missing", "empty"])
@pytest.mark.parametrize("where", WHERE)
def test_a_session_without_changes_renders_its_transcript_as_today(
    tmp_path: Path, where: str, changes: str
) -> None:
    """A pin: lines, labels, avatars and meta text are unchanged."""
    turns = [_turn(1, "First.", created_at=T1), _turn(2, "Second.", created_at=T2)]
    if where == "active":
        view = _session(turns=turns)
        steps = [_render(view)]
    else:
        view = _history_session(turns=turns)
        steps = [_render(view), _history()]
    if changes == "missing":
        del view["mode_changes"]
    report = _run(steps, tmp_path)
    lines = _transcript_of(report, where)
    assert _shape(lines) == _as_today(turns)
    assert not _mode_lines(lines)


# --- 9. Text, never markup ----------------------------------------------------------


def _payload(field: str) -> str:
    return f"<img src=x onerror=alert('{field}')>"


@pytest.mark.parametrize("where", WHERE)
def test_change_values_render_as_text_never_markup(tmp_path: Path, where: str) -> None:
    payloads = {
        field: _payload(field) for field in ("header_agent_id", "agent_id", "requested_by", "at")
    }
    entry = {
        "from": "guided",
        "to": "agent",
        "agent_id": payloads["agent_id"],
        "requested_by": payloads["requested_by"],
        "stage_id": "openness",
        "at": payloads["at"],
    }
    turns = [_turn(1, "First.", created_at=T1)]
    if where == "active":
        view = _session(
            mode="agent", agent_id=payloads["header_agent_id"], turns=turns, mode_changes=[entry]
        )
        steps = [_render(view)]
    else:
        view = _history_session(
            mode="agent", agent_id=payloads["header_agent_id"], turns=turns, mode_changes=[entry]
        )
        steps = [_render(view), _history()]
    report = _run(steps, tmp_path)
    shot = report["steps"][-1]
    assigned = [item["value"] for step in report["steps"] for item in step["inner_html"]]
    assert payloads["header_agent_id"] in _chip(shot)
    lines = _transcript_of(report, where)
    text = "".join(line["text"] for line in _mode_lines(lines))
    for field in ("agent_id", "requested_by", "at"):
        assert payloads[field] in text, f"{field} never shown as text"
    for field, value in payloads.items():
        assert not any(value in html for html in assigned), f"{field} reached innerHTML"


# --- 10. Approval -------------------------------------------------------------------


def _approve(session: dict[str, Any], tmp_path: Path) -> dict[str, Any]:
    report = _run([_render(session), {"op": "approve"}], tmp_path)
    assert report["steps"][-1]["page_error"] is None, report["steps"][-1]["page_error"]
    posts = _posts(report["steps"][-1])
    assert len(posts) == 1, posts
    assert posts[0]["url"] == "/elicitation/sessions/session-1/approve"
    body: dict[str, Any] = posts[0]["body"]
    return body


def _awaiting(**extra: Any) -> dict[str, Any]:
    return {
        "status": "awaiting_approval",
        "allowed_actions": ["approve", "revise", "cancel"],
        **extra,
    }


def test_guided_session_that_was_in_agent_mode_approves_as_its_researcher(
    tmp_path: Path,
) -> None:
    view = _session(**_awaiting(mode_changes=[_change("agent", T1, requested_by="dr-lee")]))
    assert _approve(view, tmp_path)["approved_by"] == "dr-lee"


def test_guided_session_after_a_return_approves_as_its_researcher(tmp_path: Path) -> None:
    view = _session(
        **_awaiting(
            researcher_id="dr-park",
            mode_changes=[
                _change("agent", T1, requested_by="dr-park"),
                _change("guided", T2, requested_by="dr-park"),
            ],
        )
    )
    assert _approve(view, tmp_path)["approved_by"] == "dr-park"


def test_agent_session_approves_as_its_researcher(tmp_path: Path) -> None:
    """A pin: an agent session already names its researcher (#369)."""
    view = _agent_session(**_awaiting(researcher_id="dr-lee"))
    assert _approve(view, tmp_path)["approved_by"] == "dr-lee"


@pytest.mark.parametrize("changes", ["missing", "empty"])
def test_guided_session_never_in_agent_mode_approves_as_researcher(
    tmp_path: Path, changes: str
) -> None:
    """A pin: a guided session with no change keeps ``approved_by: 'researcher'``."""
    view = _session(**_awaiting(researcher_id="dr-lee"))
    if changes == "missing":
        del view["mode_changes"]
    assert _approve(view, tmp_path)["approved_by"] == "researcher"


# --- 11. The session view's turns ---------------------------------------------------


def test_each_view_turn_carries_its_stored_created_at(
    service: GenesisService,  # noqa: F811
) -> None:
    session_id = _start_guided(service)
    service.submit_elicitation_message(session_id, "A complete bounded governance study.")
    service.change_elicitation_mode(session_id, "agent", requested_by=RESEARCHER, agent_id=AGENT)
    service.record_elicitation_statement(
        session_id, "The researcher's account of the study.", recorded_by=AGENT
    )
    before = _store_bytes(service)
    view = service.get_elicitation(session_id)
    assert _store_bytes(service) == before
    stored = _stored(service, session_id)
    assert len(view["turns"]) == len(stored.turns) >= 2
    for shown, turn in zip(view["turns"], stored.turns, strict=True):
        assert set(shown) == GUIDED_TURN_KEYS | {"recorded_by", "created_at"}
        assert shown["created_at"] == turn.created_at
        assert shown["id"] == turn.id
    assert set(view) == GUIDED_VIEW_KEYS | {"mode_changes", "pending_proposed_by"}


def test_a_guided_view_turn_carries_created_at_and_nothing_else_new(
    service: GenesisService,  # noqa: F811
) -> None:
    session_id = _start_guided(service)
    service.submit_elicitation_message(session_id, "A complete bounded governance study.")
    view = service.get_elicitation(session_id)
    stored = _stored(service, session_id)
    assert view["turns"]
    assert view["turns"] == [
        {
            "id": turn.id,
            "stage_id": turn.stage_id,
            "question": turn.question,
            "answer": turn.answer,
            "response_mode": turn.response_mode,
            "provider": turn.provider,
            "model": turn.model,
            "recorded_by": turn.recorded_by,
            "created_at": turn.created_at,
        }
        for turn in stored.turns
    ]


# --- 12. The real producer and consumer ---------------------------------------------


def _workflow_for(view: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": view["workflow_id"],
        "version": view.get("workflow_version"),
        "stages": [{"id": stage, "title": stage} for stage in view["stages"]],
    }


def _plain(view: dict[str, Any]) -> dict[str, Any]:
    return dict(json.loads(json.dumps(view)))


def _portal_request(tmp_path: Path, view: dict[str, Any], click: dict[str, Any]) -> dict[str, Any]:
    report = _run([_render(view), click], tmp_path, workflow=_workflow_for(view))
    posts = _posts(report["steps"][1])
    assert len(posts) == 1, posts
    return posts[0]


def _post(client: TestClient, item: dict[str, Any]) -> dict[str, Any]:
    response = client.post(
        item["url"],
        json=item["body"],
        headers={"Idempotency-Key": _idempotency_key(item)},
    )
    assert response.status_code == 200, response.text
    return dict(response.json())


def test_real_views_and_route_carry_a_session_across_modes_in_the_portal(
    service: GenesisService,  # noqa: F811
    tmp_path: Path,
) -> None:
    client = TestClient(create_app(service=service), base_url=BASE_URL)
    session_id = _start_guided(service)
    answer = "A complete bounded governance study."
    service.submit_elicitation_message(session_id, answer)
    guided = _plain(service.get_elicitation(session_id))
    stage = guided["current_stage"]
    assert guided["mode"] == "guided"
    assert [turn for turn in guided["turns"] if turn["stage_id"] == stage]

    shot = _run([_render(guided)], tmp_path, workflow=_workflow_for(guided))["steps"][0]
    assert _chip(shot).strip() == "Guided"
    assert _displayed(shot, AGENT_BTN) and not _displayed(shot, GUIDED_BTN)
    assert not _code_tab(shot)["visible"]

    # The portal's own request, sent to the real route.
    (tmp_path / "a").mkdir()
    to_agent = _portal_request(
        tmp_path / "a", guided, _click(AGENT_BTN, prompt=f" {AGENT} ", reply=guided)
    )
    assert to_agent["body"]["agent_id"] == AGENT
    assert to_agent["body"]["requested_by"] == guided["researcher_id"]
    replied = _post(client, to_agent)
    assert replied["mode"] == "agent" and replied["agent_id"] == AGENT
    agent_view = _plain(service.get_elicitation(session_id))
    assert agent_view["mode"] == "agent"

    shot = _run([_render(agent_view)], tmp_path, workflow=_workflow_for(agent_view))["steps"][0]
    _assert_agent_chip(shot, AGENT)
    assert _displayed(shot, GUIDED_BTN) and not _displayed(shot, AGENT_BTN)
    assert _code_tab(shot)["visible"]

    statement = "The study needs a scoring rule written as code."
    service.record_elicitation_statement(session_id, statement, recorded_by=AGENT)
    with_statement = _plain(service.get_elicitation(session_id))

    (tmp_path / "b").mkdir()
    to_guided = _portal_request(
        tmp_path / "b", with_statement, _click(GUIDED_BTN, confirm=True, reply=with_statement)
    )
    assert "agent_id" not in to_guided["body"]
    replied = _post(client, to_guided)
    assert replied["mode"] == "guided"
    final = _plain(service.get_elicitation(session_id))
    changes = final["mode_changes"]
    assert [(entry["from"], entry["to"]) for entry in changes] == [
        ("guided", "agent"),
        ("agent", "guided"),
    ]
    assert all(entry["requested_by"] == final["researcher_id"] for entry in changes)
    assert all(entry["stage_id"] == stage for entry in changes)
    assert final["current_stage"] == stage

    report = _run([_render(final)], tmp_path, workflow=_workflow_for(final))
    shot = report["steps"][0]
    assert _chip(shot).strip() == "Guided"
    assert _displayed(shot, AGENT_BTN) and not _displayed(shot, GUIDED_BTN)
    assert not _code_tab(shot)["visible"]
    lines = shot["transcript"]
    assert _order(lines, changes) == [
        answer,
        f"change@{changes[0]['at']}",
        statement,
        f"change@{changes[1]['at']}",
    ]
    said = [line for line in lines if line["bubble"] == statement]
    assert len(said) == 1 and AGENT in said[0]["text"]
    modes = _mode_lines(lines)
    _assert_change_line(modes[0], changes[0])
    _assert_change_line(modes[1], changes[1])


# --- 13. Architecture ---------------------------------------------------------------


def _normalized(text: str) -> str:
    return re.sub(r"\s+", " ", text)


def _changing_the_mode() -> str:
    text = read_private(ARCHITECTURE)
    start = text.index("### 5.1 ")
    end = text.index("### 5.2 ", start)
    section = text[start:end]
    at = section.index("**Changing the mode.**")
    stop = section.find("Guarantees enforced by deterministic code", at)
    return _normalized(section[at : stop if stop >= 0 else len(section)])


def test_architecture_says_how_the_portal_offers_the_change_of_mode() -> None:
    paragraph = _changing_the_mode()
    lowered = paragraph.lower()
    assert "portal" in lowered
    assert "Continue in agent mode" in paragraph
    assert "Return to guided" in paragraph
    assert re.search(r"agent[ _]id", paragraph)
    assert "transcript" in lowered
    assert "mode_changes" in paragraph
    assert re.search(r"\btext\b", lowered)
    assert "Approve" in paragraph
    assert "researcher_id" in paragraph


def test_architecture_web_ui_names_the_change_of_mode() -> None:
    text = read_private(ARCHITECTURE)
    start = text.index("### Web UI")
    end = text.index("### CLI", start)
    web_ui = _normalized(text[start:end]).lower()
    assert re.search(
        r"continue in agent mode|return to guided|change (of|the session'?s?|its) mode", web_ui
    ), web_ui
