"""Issue #369: the portal shows an agent session's proposal before Approve.

The tests reach the slice only through the entry points the Issue names:
``renderElicitation``, ``showElicitationTab`` and ``approveElicitation`` in
``src/genesis/static/ui.html``, with ``request`` replaced by a recorder. The
stage-history view is reached through ``viewElicitationStage``, the page's
existing handler for it, which calls the same ``renderConversationTurns``.

The page's script runs under Node's ``vm`` with a fake DOM, as the harness in
``tests/test_elicitation_edit_without_draft.py`` does, with three differences
the specification review asked for:

- the page's static elements are parsed from ``ui.html`` itself, so a control
  absent from the page (or never created by the script) reads as absent rather
  than being fabricated by ``getElementById``;
- ``querySelectorAll('.review-tab')`` returns the page's real review tabs (and
  any the script creates), so a tab's visibility is the page's;
- every ``innerHTML`` assignment (and ``outerHTML`` / ``insertAdjacentHTML``)
  is logged, so a test can show no agent-supplied value became markup.

Criterion 6 feeds the harness a view from ``GenesisService.get_elicitation`` on
an offline agent session (``tests/test_agent_session_routes_and_portal.py``'s
set-up). Criterion 9 reads ``docs/GENESIS_Architecture.md`` as text. No test
opens a network connection or calls a real provider.
"""

from __future__ import annotations

import copy
import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest

from genesis.service import GenesisService
from tests.private_documents import read_private
from tests.test_agent_code_proposals_previewed import RULES
from tests.test_agent_edits_through_session import (
    AGENT,
    _drive_to,
    _start_agent,
    service,  # noqa: F401  (the offline service fixture)
)
from tests.test_agent_session_routes_and_portal import OPENNESS_WITH_CODE, _http_proposal

REPO = Path(__file__).resolve().parent.parent
UI = REPO / "src" / "genesis" / "static" / "ui.html"
ARCHITECTURE = REPO / "docs" / "GENESIS_Architecture.md"

GUIDED_TABS = ["diff", "full", "meta", "validation", "intent"]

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
  addEventListener() {} removeEventListener() {} focus() {} blur() {} click() {}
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
    if (/^on/.test(name)) continue;
    if (name === 'value') { el._value = value; continue; }
    el.setAttribute(name, value);
  }
  if (el.dataset.reviewTab !== undefined) el._text = following.trim();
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
global.confirm = () => true; global.alert = () => {}; global.prompt = () => null;
global.localStorage = {getItem() { return null; }, setItem() {}, removeItem() {}};
global.fetch = async () => { throw new Error('no network in this test'); };
vm.runInThisContext(html.match(/<script>([\s\S]*?)<\/script>/)[1]);

const requests = [];
let reply = null;
global.__record = (url, options) => {
  const body = options && typeof options.body === 'string' ? JSON.parse(options.body) : (options && options.body) || null;
  requests.push({url, method: (options && options.method) || 'GET', body});
  if (/^\/elicitation\/workflows\//.test(url)) return scenario.workflow || {stages: []};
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
    return {
      text: line.textContent,
      avatar: pick('transcript-avatar'),
      speaker: pick('transcript-speaker'),
      bubble: pick('transcript-bubble'),
      meta: pick('transcript-meta'),
    };
  });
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
    history: transcript('stage-history-transcript'),
    all_text: statics.map(el => el.textContent).join('\n'),
  };
}

(async () => {
  const steps = [];
  for (const step of scenario.steps) {
    const logStart = innerHtmlLog.length;
    let error = null;
    try {
      if (step.op === 'render') {
        vm.runInThisContext(`elicitationSessionId = ${JSON.stringify(step.session.session_id)};`);
        reply = step.reply || step.session;
        renderElicitation(step.session);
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
    const shot = snapshot(step.op + (step.tab ? ':' + step.tab : ''), error);
    shot.inner_html = innerHtmlLog.slice(logStart);
    steps.push(shot);
  }
  process.stdout.write(JSON.stringify({steps, requests}));
})().catch(e => { process.stderr.write(String(e && e.stack || e)); process.exit(2); });
"""  # noqa: E501  (JavaScript run by Node, kept as written)


def _run(
    steps: list[dict[str, Any]],
    tmp_path: Path,
    *,
    ids: list[str] | None = None,
    workflow: dict[str, Any] | None = None,
) -> dict[str, Any]:
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is required for UI handler tests")
    scenario = {
        "steps": steps,
        "ids": ids or ["workspace-session-mode", "review-proposer", "elicitation-preview-tab"],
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

RULES_TEXT = "def score(invocation):\n    return {'counter': 1}\n"
SCORING_ENTRY = {"id": "tally-rule", "module": "scoring", "function": "tally"}
SCORE_ENTRY = {
    "id": "score-rule",
    "module": "rules",
    "function": "score",
    "assumption": "The score rule sets the counter.",
    "draws_random": False,
    "evidence_refs": ["turn-2"],
}
CODE_DIFF = "--- a/code/rules.py\n+++ b/code/rules.py\n@@ -0,0 +1,2 @@\n+def score(invocation):\n"
YAML_DIFF = "--- a/openness.yaml\n+++ b/openness.yaml\n@@\n+processes: []\n"


def _preview(**extra: Any) -> dict[str, Any]:
    preview: dict[str, Any] = {
        "yaml_files": {"openness.yaml": "processes: []\n"},
        "diffs": {"openness.yaml": YAML_DIFF},
        "evidence": [{"target": "/openness/processes", "source_turns": [3]}],
        "assumptions": ["The counter starts at zero."],
        "unresolved_questions": [],
        "checklist_changes": [],
        "validation": {"errors": [], "warnings": []},
        "intent_check": {"status": "disabled", "findings": [], "acknowledged": []},
        "invalidations": [],
    }
    preview.update(extra)
    return preview


def _agent_preview(**extra: Any) -> dict[str, Any]:
    fields: dict[str, Any] = {
        "diffs": {"openness.yaml": YAML_DIFF, "code/rules.py": CODE_DIFF},
        "declarations": [{"entry": SCORE_ENTRY, "module": "rules", "module_text": RULES_TEXT}],
    }
    fields.update(extra)
    return _preview(**fields)


def _turn(turn_id: int, answer: str, **extra: Any) -> dict[str, Any]:
    turn = {
        "id": turn_id,
        "stage_id": "openness",
        "question": "Which processes run each phase?",
        "answer": answer,
        "response_mode": "free_form",
        "provider": None,
        "model": None,
        "recorded_by": None,
    }
    turn.update(extra)
    return turn


def _session(
    *,
    mode: str | None = "guided",
    agent_id: str | None = None,
    researcher_id: str = "researcher",
    turns: list[dict[str, Any]] | None = None,
    pending_preview: dict[str, Any] | None = None,
    pending_proposed_by: str | None = None,
    current_stage: str = "openness",
    stages: dict[str, Any] | None = None,
) -> dict[str, Any]:
    review = pending_preview is not None
    view: dict[str, Any] = {
        "session_id": "session-1",
        "specification_id": "portal-study",
        "workflow_id": "three-layer-study",
        "model_profile_id": "assistant",
        "researcher_id": researcher_id,
        "mode": mode,
        "agent_id": agent_id,
        "current_stage": current_stage,
        "status": "awaiting_approval" if review else "clarifying",
        "base_specification_version": 4,
        "current_question": "Review the proposal.",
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
        or {
            current_stage: {
                "id": current_stage,
                "status": "awaiting_approval" if review else "clarifying",
                "turn_count": 1,
                "review_mode": review,
            }
        },
        "turns": turns if turns is not None else [_turn(3, "Score each phase.")],
        "invalidations": [],
        "pending_preview": pending_preview,
        "pending_proposed_by": pending_proposed_by,
        "last_assistant_attempts": [],
        "allowed_actions": (
            ["approve", "revise", "submit_message", "cancel"] if review else ["submit_message"]
        ),
        "editable_sections": {},
    }
    if mode is None:
        del view["mode"]
        del view["agent_id"]
    return view


def _agent_session(**extra: Any) -> dict[str, Any]:
    fields: dict[str, Any] = {
        "mode": "agent",
        "agent_id": "agent-x",
        "researcher_id": "dr-lee",
        "turns": [_turn(3, "Score each phase.", recorded_by="agent-x")],
        "pending_preview": _agent_preview(),
        "pending_proposed_by": "agent-x",
    }
    fields.update(extra)
    return _session(**fields)


def _render(session: dict[str, Any], **extra: Any) -> dict[str, Any]:
    return {"op": "render", "session": session, **extra}


def _tab(tab: str) -> dict[str, Any]:
    return {"op": "tab", "tab": tab}


# --- 1. The session header ----------------------------------------------------------


def test_agent_session_header_names_agent_mode_and_the_agent(tmp_path: Path) -> None:
    shot = _run([_render(_agent_session())], tmp_path)["steps"][0]
    chip = shot["ids"]["workspace-session-mode"]
    assert chip is not None, "the page has no workspace-session-mode element"
    assert chip["visible"]
    assert "agent-x" in chip["text"]
    assert "agent" in chip["text"].replace("agent-x", "").lower()


@pytest.mark.parametrize("mode", ["guided", None], ids=["guided", "no-mode-key"])
def test_guided_session_header_reads_guided(tmp_path: Path, mode: str | None) -> None:
    shot = _run([_render(_session(mode=mode))], tmp_path)["steps"][0]
    chip = shot["ids"]["workspace-session-mode"]
    assert chip is not None, "the page has no workspace-session-mode element"
    assert chip["text"].strip() == "Guided"


def test_header_drops_the_agent_when_a_guided_session_follows(tmp_path: Path) -> None:
    report = _run([_render(_agent_session()), _render(_session())], tmp_path)
    chip = report["steps"][1]["ids"]["workspace-session-mode"]
    assert chip is not None, "the page has no workspace-session-mode element"
    assert chip["text"].strip() == "Guided"
    assert "agent-x" not in chip["text"]


# --- 2. The transcript --------------------------------------------------------------


def _answer_line(lines: list[dict[str, Any]], answer: str) -> dict[str, Any]:
    found = [line for line in lines if line["bubble"] == answer]
    assert len(found) == 1, lines
    return found[0]


def _assert_as_today(lines: list[dict[str, Any]], answer: str, turn_id: int) -> None:
    line = _answer_line(lines, answer)
    assert line["avatar"] == "You"
    assert line["speaker"] == "You"
    assert line["meta"] == f"free form · turn {turn_id}"
    question = lines[lines.index(line) - 1]
    assert question["speaker"] == "Assistant"
    assert question["avatar"] == "AI"
    assert question["meta"] == f"turn {turn_id}"


def test_agent_recorded_turn_names_its_recorder(tmp_path: Path) -> None:
    shot = _run([_render(_agent_session())], tmp_path)["steps"][0]
    line = _answer_line(shot["transcript"], "Score each phase.")
    assert "agent-x" in line["text"]


def test_turn_without_a_recorder_renders_as_today(tmp_path: Path) -> None:
    turns = [
        _turn(3, "Score each phase.", recorded_by=None),
        {key: value for key, value in _turn(4, "Count once.").items() if key != "recorded_by"},
    ]
    for view in (_session(turns=turns), _agent_session(turns=turns)):
        shot = _run([_render(view)], tmp_path)["steps"][0]
        _assert_as_today(shot["transcript"], "Score each phase.", 3)
        _assert_as_today(shot["transcript"], "Count once.", 4)
        assert "agent-x" not in "".join(line["text"] for line in shot["transcript"])


def _history_session(**extra: Any) -> dict[str, Any]:
    stages = {
        "openness": {"id": "openness", "status": "approved", "turn_count": 1},
        "theory": {"id": "theory", "status": "clarifying", "turn_count": 0},
    }
    return _agent_session(
        current_stage="theory",
        stages=stages,
        pending_preview=None,
        pending_proposed_by=None,
        **extra,
    )


def test_stage_history_names_the_agent_recorder(tmp_path: Path) -> None:
    report = _run([_render(_history_session()), {"op": "history", "stage": "openness"}], tmp_path)
    line = _answer_line(report["steps"][1]["history"], "Score each phase.")
    assert "agent-x" in line["text"]


def test_stage_history_turn_without_a_recorder_renders_as_today(tmp_path: Path) -> None:
    session = _history_session(turns=[_turn(3, "Score each phase.", recorded_by=None)])
    report = _run([_render(session), {"op": "history", "stage": "openness"}], tmp_path)
    _assert_as_today(report["steps"][1]["history"], "Score each phase.", 3)


# --- 3. The proposer ----------------------------------------------------------------


def test_review_panel_names_the_proposer(tmp_path: Path) -> None:
    shot = _run([_render(_agent_session())], tmp_path)["steps"][0]
    proposer = shot["ids"]["review-proposer"]
    assert proposer is not None, "the page has no review-proposer element"
    assert proposer["visible"]
    assert "agent-x" in proposer["text"]


def test_evidence_tab_names_the_proposer_and_keeps_the_evidence(tmp_path: Path) -> None:
    preview = _agent_preview(
        evidence=[
            {"target": "/openness/processes", "source_turns": [3]},
            {"target": "/code/rules.py", "source_turns": [3]},
        ],
        assumptions=["The counter starts at zero.", "One process per phase."],
    )
    report = _run([_render(_agent_session(pending_preview=preview)), _tab("meta")], tmp_path)
    text = report["steps"][1]["ids"]["elicitation-preview-tab"]["text"]
    assert "agent-x" in text
    for needle in (
        "/openness/processes",
        "/code/rules.py",
        "The counter starts at zero.",
        "One process per phase.",
    ):
        assert needle in text, needle


def test_proposer_line_hides_once_no_proposer_is_pending(tmp_path: Path) -> None:
    after_approval = _agent_session(
        pending_proposed_by=None, pending_preview=None, turns=[_turn(3, "Score each phase.")]
    )
    report = _run([_render(_agent_session()), _render(after_approval)], tmp_path)
    proposer = report["steps"][1]["ids"]["review-proposer"]
    assert proposer is not None, "the page has no review-proposer element"
    assert not proposer["visible"]


def test_proposer_line_hidden_for_a_guided_draft(tmp_path: Path) -> None:
    report = _run(
        [_render(_agent_session()), _render(_session(pending_preview=_preview()))], tmp_path
    )
    proposer = report["steps"][1]["ids"]["review-proposer"]
    assert proposer is not None, "the page has no review-proposer element"
    assert not proposer["visible"]


# --- 4. The Code tab's visibility ---------------------------------------------------


def test_code_tab_is_visible_in_an_agent_session(tmp_path: Path) -> None:
    shot = _run([_render(_agent_session())], tmp_path)["steps"][0]
    code = [tab for tab in shot["tabs"] if tab["tab"] == "code"]
    assert len(code) == 1, shot["tabs"]
    assert code[0]["visible"]
    assert code[0]["label"] == "Code"
    shown = [tab["tab"] for tab in shot["tabs"] if tab["visible"]]
    assert [tab for tab in shown if tab != "code"] == GUIDED_TABS


def test_guided_session_tabs_are_as_today(tmp_path: Path) -> None:
    report = _run(
        [_render(_agent_session()), _render(_session(pending_preview=_preview()))], tmp_path
    )
    shot = report["steps"][1]
    assert [tab["tab"] for tab in shot["tabs"] if tab["visible"]] == GUIDED_TABS
    assert [tab["tab"] for tab in shot["tabs"] if tab["active"]] == ["diff"]


def test_guided_session_tabs_on_first_render_are_as_today(tmp_path: Path) -> None:
    """A pin: a guided session's tabs and default tab, unchanged by the slice."""
    shot = _run([_render(_session(pending_preview=_preview()))], tmp_path)["steps"][0]
    assert [tab["tab"] for tab in shot["tabs"] if tab["visible"]] == GUIDED_TABS
    assert [tab["tab"] for tab in shot["tabs"] if tab["active"]] == ["diff"]
    text = shot["ids"]["elicitation-preview-tab"]["text"]
    assert text == f"--- openness.yaml\n{YAML_DIFF}"


# --- 5. The Code tab's contents ------------------------------------------------------


def _code_text(report: dict[str, Any]) -> str:
    shot = report["steps"][-1]
    target = shot["ids"]["elicitation-preview-tab"]
    assert target is not None and target["visible"]
    return str(target["text"])


def _entry(entry: Any) -> str:
    return json.dumps(entry, indent=2, ensure_ascii=False)


def test_code_tab_shows_each_declaration_beside_its_code_then_the_code_diffs(
    tmp_path: Path,
) -> None:
    scoring_text = "def tally(invocation):\n    return {'counter': 7}\n"
    other_diff = "--- a/code/scoring.py\n+++ b/code/scoring.py\n@@ -0,0 +1 @@\n+def tally():\n"
    preview = _agent_preview(
        declarations=[
            {"entry": SCORE_ENTRY, "module": "rules", "module_text": RULES_TEXT},
            {"entry": SCORING_ENTRY, "module": "scoring", "module_text": scoring_text},
        ],
        diffs={
            "openness.yaml": YAML_DIFF,
            "code/rules.py": CODE_DIFF,
            "code/scoring.py": other_diff,
        },
    )
    text = _code_text(
        _run([_render(_agent_session(pending_preview=preview)), _tab("code")], tmp_path)
    )

    positions = []
    for module, entry, module_text in (
        ("rules", SCORE_ENTRY, RULES_TEXT),
        ("scoring", SCORING_ENTRY, scoring_text),
    ):
        start = text.index(_entry(entry))
        assert module in text
        assert text.index(module_text, start) > start
        positions.append(start)
    assert positions == sorted(positions)
    last_code = text.index(scoring_text, positions[-1]) + len(scoring_text)
    for name, diff in (("code/rules.py", CODE_DIFF), ("code/scoring.py", other_diff)):
        at = text.index(name, last_code)
        assert text.index(diff, at) > at


def test_code_tab_says_when_a_module_is_missing_and_shows_the_rest(tmp_path: Path) -> None:
    malformed = ["not", "a", "mapping"]
    preview = _agent_preview(
        declarations=[
            {"entry": SCORING_ENTRY, "module": "scoring", "module_text": None},
            {"entry": malformed, "module": None, "module_text": None},
            {"entry": SCORE_ENTRY, "module": "rules", "module_text": RULES_TEXT},
        ]
    )
    text = _code_text(
        _run([_render(_agent_session(pending_preview=preview)), _tab("code")], tmp_path)
    )
    first = text.index(_entry(SCORING_ENTRY))
    second = text.index(_entry(malformed), first)
    third = text.index(_entry(SCORE_ENTRY), second)
    assert "not found" in text[first:second].lower()
    assert "not found" in text[second:third].lower()
    assert text.index(RULES_TEXT, third) > third
    assert "code/rules.py" in text[third:] and CODE_DIFF in text[third:]


def test_code_tab_says_when_the_proposal_carries_no_package_code(tmp_path: Path) -> None:
    preview = _agent_preview(declarations=[], diffs={"openness.yaml": YAML_DIFF})
    text = _code_text(
        _run([_render(_agent_session(pending_preview=preview)), _tab("code")], tmp_path)
    )
    assert "no package code" in text.lower()
    assert YAML_DIFF not in text


# --- 6. The real producer's view ----------------------------------------------------


def test_code_tab_renders_the_service_s_own_view(
    service: GenesisService,  # noqa: F811
    tmp_path: Path,
) -> None:
    session_id = _start_agent(service)
    _drive_to(service, session_id, "openness")
    service.record_elicitation_statement(
        session_id, "The score rule sets the counter each phase.", recorded_by=AGENT
    )
    proposal = _http_proposal(
        service.get_elicitation(session_id), copy.deepcopy(OPENNESS_WITH_CODE)
    )
    service.propose_elicitation_edit(session_id, proposal, proposed_by=AGENT)
    view = json.loads(json.dumps(service.get_elicitation(session_id)))
    preview = view["pending_preview"]
    assert view["mode"] == "agent" and preview["declarations"]
    assert "code/rules.py" in preview["diffs"]
    workflow = {
        "id": view["workflow_id"],
        "version": view["workflow_version"],
        "stages": [{"id": stage, "title": stage} for stage in view["stages"]],
    }

    report = _run([_render(view), _tab("code")], tmp_path, workflow=workflow)
    text = _code_text(report)
    for item in preview["declarations"]:
        assert item["module_text"], item
        assert item["module_text"] in text
        assert _entry(item["entry"]) in text
    assert RULES in text
    assert preview["diffs"]["code/rules.py"] in text
    proposer = report["steps"][0]["ids"]["review-proposer"]
    assert proposer is not None and AGENT in proposer["text"]


# --- 7. Text, never markup ----------------------------------------------------------


def _payload(field: str) -> str:
    return f"<img src=x onerror=alert('{field}')>"


def test_agent_supplied_values_render_as_text_never_markup(tmp_path: Path) -> None:
    payloads = {
        field: _payload(field)
        for field in (
            "agent_id",
            "answer",
            "recorded_by",
            "proposed_by",
            "evidence",
            "entry",
            "module",
            "module_text",
            "code_diff",
        )
    }
    preview = _agent_preview(
        evidence=[payloads["evidence"]],
        declarations=[
            {
                "entry": {"id": "score-rule", "assumption": payloads["entry"]},
                "module": payloads["module"],
                "module_text": payloads["module_text"],
            }
        ],
        diffs={"openness.yaml": YAML_DIFF, "code/rules.py": payloads["code_diff"]},
    )
    session = _agent_session(
        agent_id=payloads["agent_id"],
        turns=[_turn(3, payloads["answer"], recorded_by=payloads["recorded_by"])],
        pending_preview=preview,
        pending_proposed_by=payloads["proposed_by"],
    )

    report = _run([_render(session), _tab("meta"), _tab("code"), _tab("diff")], tmp_path)
    texts = [shot["all_text"] for shot in report["steps"]]
    assigned = [entry["value"] for shot in report["steps"] for entry in shot["inner_html"]]
    for field, value in payloads.items():
        assert any(value in text for text in texts), f"{field} never shown as text"
        assert not any(value in html for html in assigned), f"{field} reached innerHTML"


# --- 8. Approval --------------------------------------------------------------------


def _with_contradiction(preview: dict[str, Any]) -> dict[str, Any]:
    preview["intent_check"] = {
        "status": "ok",
        "findings": [
            {
                "id": "finding-1",
                "verdict": "contradicted",
                "declaration": "/openness/processes",
                "researcher_said": "Score each phase.",
                "draft_says": "processes: []",
                "consequence": "no process scores",
            }
        ],
        "acknowledged": [],
    }
    return preview


def _approve(session: dict[str, Any], tmp_path: Path) -> dict[str, Any]:
    report = _run([_render(session), {"op": "tick"}, {"op": "approve"}], tmp_path)
    assert report["steps"][-1]["page_error"] is None, report["steps"][-1]["page_error"]
    posts = [item for item in report["requests"] if item["method"] == "POST"]
    assert len(posts) == 1, posts
    assert posts[0]["url"] == "/elicitation/sessions/session-1/approve"
    body: dict[str, Any] = posts[0]["body"]
    assert body["acknowledged_findings"] == ["finding-1"]
    assert body["expected_version"] == 4
    return body


def test_agent_session_approval_names_the_session_researcher(tmp_path: Path) -> None:
    session = _agent_session(pending_preview=_with_contradiction(_agent_preview()))
    assert _approve(session, tmp_path)["approved_by"] == "dr-lee"


def test_guided_session_approval_names_researcher_as_today(tmp_path: Path) -> None:
    session = _session(researcher_id="dr-lee", pending_preview=_with_contradiction(_preview()))
    assert _approve(session, tmp_path)["approved_by"] == "researcher"


# --- 9. Architecture ----------------------------------------------------------------


def _section(text: str, heading: str, following: str) -> str:
    start = text.index(heading)
    end = text.index(following, start + len(heading))
    return text[start:end]


def test_architecture_describes_the_agent_session_in_the_portal() -> None:
    text = read_private(ARCHITECTURE)
    lifecycle = _section(text, "### 5.1", "### 5.2")
    agent = lifecycle[lifecycle.index("**Agent-mode sessions.**") :]
    agent = agent[: agent.index("\n\n")]
    assert "portal" in agent.lower()
    assert "Code tab" in agent
    assert "code/" in agent
    portal = agent[agent.lower().index("portal") :]
    assert "researcher_id" in portal


def test_architecture_web_ui_names_the_code_tab_and_agent_header() -> None:
    text = read_private(ARCHITECTURE)
    web_ui = _section(text, "### Web UI", "### CLI")
    assert "Code tab" in web_ui
    assert "agent" in web_ui.lower()
