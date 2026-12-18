"""A workflow-definition reply refreshes the rail without replacing the editor (Issue #234).

Review #233 found that when the portal receives the workflow version the shown
session recorded, ``loadElicitationWorkflow`` re-rendered the whole stage view,
which reloaded ``draft-editor-content`` and erased unsaved YAML. These cases run
the page's own script in the Node harness of
``tests/test_stage_rail_session_version.py``; they are skipped when ``node`` is
absent.

The harness's generic element has no select semantics, so ``draft-editor-file``
is replaced, before the page loads, by one that behaves like a browser's
``<select>``: ``options`` are its children, its value is the chosen option or
the first one, and replacing its options resets the choice.

Entry points: ``renderElicitation``, ``resumeElicitation``, ``loadDraftEditorFile``
and ``saveDraftEdit`` in ``src/genesis/static/ui.html``, the rail's own buttons,
and the DOM ids ``draft-editor``, ``draft-editor-file``, ``draft-editor-content``,
``current-stage-title``, ``workspace-stage-summary`` and ``stage-history-title``.
No provider is called.
"""

from __future__ import annotations

from tests.test_stage_rail_session_version import _run_page

V1_URL = "/elicitation/workflows/three-layer-study?version=1"

# Runs after the harness and before the page: a select-like draft-editor-file,
# editor helpers, and the sessions the cases render.
SETUP = r"""
function selectElement() {
  const node = element('select');
  let chosen = null;
  Object.defineProperty(node, 'options', {get(){ return this.children; }});
  Object.defineProperty(node, 'value', {
    get(){
      const options = this.children;
      if (!options.length) return '';
      const hit = options.find(option => option.value === chosen);
      return hit ? hit.value : options[0].value;
    },
    set(value){ chosen = value; }});
  node.replaceChildren = function(...nodes){
    this.children = nodes.filter(n => n && typeof n === 'object'); chosen = null; };
  return node;
}
elements.set('draft-editor-file', selectElement());
const editor = () => document.getElementById('draft-editor-content');
const fileSelect = () => document.getElementById('draft-editor-file');
const listed = () => fileSelect().options.map(option => option.value);

function editable(id, version, sections) {
  const base = session(id, 'three-layer-study', version);
  return {...base, allowed_actions:['edit_draft'], editable_sections:sections};
}
SESSIONS['edit-v1'] = editable('edit-v1', '1', {'theory.yaml':'saved: true\n'});
SESSIONS['edit-v1-two'] = editable('edit-v1-two', '1',
  {'study.yaml':'study: saved\n', 'theory.yaml':'saved: true\n'});
SESSIONS['edit-v2'] = editable('edit-v2', '2', {'theory.yaml':'latest: saved\n'});
SESSIONS['preview-v1'] = {...session('preview-v1', 'three-layer-study', '1'),
  allowed_actions:['approve_stage', 'edit_draft'],
  pending_preview:{yaml_files:{'theory.yaml':'preview: theory\n', 'study.yaml':'preview: study\n'},
    diffs:{}}};
"""


def _run(script: str, before_load: str = "") -> None:
    _run_page(script, before_load=SETUP + before_load)


# --- Criterion 1: unsaved text in the one shown file survives the reply --------------


def test_unsaved_text_survives_the_version_reply() -> None:
    _run(
        r"""
page('renderElicitation')(SESSIONS['new']);
await settle();
assert.deepEqual(shown(), V2_SHOWN);
const pending = hold('/elicitation/workflows/three-layer-study?version=1');
page('renderElicitation')(SESSIONS['edit-v1']);
await settle();
assert.ok(requested.includes('/elicitation/workflows/three-layer-study?version=1'),
  JSON.stringify(requested));
assert.equal(fileSelect().value, 'theory.yaml');
assert.equal(editor().value, 'saved: true\n', 'the editor opens on the saved section');
editor().value = 'hand-edit: keep-me\n';
pending.resolve();
await settle();
assert.equal(editor().value, 'hand-edit: keep-me\n', 'the reply must not reload the editor');
assert.equal(fileSelect().value, 'theory.yaml');
assert.deepEqual(shown(), V1_SHOWN, 'the rail, progress and titles are version 1\'s');
"""
    )


# --- Criterion 2: the selected second file and its text survive ----------------------


def test_the_selected_second_file_and_its_text_survive_the_version_reply() -> None:
    _run(
        r"""
page('renderElicitation')(SESSIONS['new']);
await settle();
const pending = hold('/elicitation/workflows/three-layer-study?version=1');
page('renderElicitation')(SESSIONS['edit-v1-two']);
await settle();
assert.deepEqual(listed(), ['study.yaml', 'theory.yaml']);
assert.equal(fileSelect().value, 'study.yaml');
assert.equal(editor().value, 'study: saved\n');
fileSelect().value = 'theory.yaml';
page('loadDraftEditorFile')();
assert.equal(editor().value, 'saved: true\n', 'selecting a file loads its saved text');
editor().value = 'theory: typed\n';
pending.resolve();
await settle();
assert.equal(fileSelect().value, 'theory.yaml', 'the second file stays selected');
assert.equal(editor().value, 'theory: typed\n', 'its typed text stays in the editor');
assert.deepEqual(shown(), V1_SHOWN);
"""
    )


# --- Criterion 3: a pending preview's editor opens once the version is held ----------


def test_the_pending_preview_editor_opens_when_the_version_arrives() -> None:
    """Pin: before the reply nothing is listed; after it, the owned file opens."""
    _run(
        r"""
page('renderElicitation')(SESSIONS['new']);
await settle();
const pending = hold('/elicitation/workflows/three-layer-study?version=1');
page('renderElicitation')(SESSIONS['preview-v1']);
await settle();
assert.deepEqual(shown(), OWN_IDS);
assert.equal(document.getElementById('draft-editor').hidden, true,
  'with no owned paths yet the editor is hidden');
assert.deepEqual(listed(), [], 'no file is listed before the version is held');
pending.resolve();
await settle();
assert.deepEqual(shown(), V1_SHOWN);
assert.equal(document.getElementById('draft-editor').hidden, false, 'the editor opens');
assert.deepEqual(listed(), ['theory.yaml'], 'only the file under /theory is offered');
assert.equal(fileSelect().value, 'theory.yaml');
assert.equal(editor().value, 'preview: theory\n', 'it shows the preview\'s text');
"""
    )


# --- Criterion 4: a shown history stage's title follows the version ------------------


def test_a_shown_history_title_follows_the_version_reply() -> None:
    _run(
        r"""
page('renderElicitation')(SESSIONS['new']);
await settle();
const pending = hold('/elicitation/workflows/three-layer-study?version=1');
page('renderElicitation')(SESSIONS['old']);
await settle();
assert.deepEqual(shown(), OWN_IDS);
document.getElementById('elicitation-stage-list').children[0].onclick();
assert.equal(document.getElementById('stage-history-view').hidden, false);
assert.equal(document.getElementById('stage-history-title').textContent, 'foundation',
  'before the reply the history title is the session\'s own id');
pending.resolve();
await settle();
assert.equal(document.getElementById('stage-history-title').textContent,
  'Groundwork as first kept', 'the history title is version 1\'s');
assert.equal(document.getElementById('stage-history-view').hidden, false,
  'the history view is still the one shown');
assert.deepEqual(shown(), V1_SHOWN, 'the active stage\'s titles and the rail are version 1\'s');
"""
    )


# --- Criterion 5: replies for a version not shown change nothing ---------------------


def test_a_discarded_reply_changes_neither_rail_nor_titles_nor_editor() -> None:
    """Pin: a version 1 reply after the latest is shown again is discarded."""
    _run(
        r"""
page('renderElicitation')(SESSIONS['edit-v2']);
await settle();
assert.deepEqual(shown(), V2_SHOWN);
const late = hold('/elicitation/workflows/three-layer-study?version=1');
page('renderElicitation')(SESSIONS['edit-v1']);
await settle();
page('renderElicitation')(SESSIONS['edit-v2']);
await settle();
assert.deepEqual(shown(), V2_SHOWN);
assert.equal(editor().value, 'latest: saved\n');
editor().value = 'latest: typed\n';
late.resolve();
await settle();
assert.deepEqual(shown(), V2_SHOWN, 'the late version 1 reply must not replace the rail');
assert.equal(editor().value, 'latest: typed\n', 'nor the editor\'s text');
assert.equal(fileSelect().value, 'theory.yaml');
"""
    )


def test_a_late_reply_of_the_latest_changes_neither_rail_nor_titles_nor_editor() -> None:
    """Pin: the page's load-time request for the latest answers after a v1 session is shown."""
    _run(
        r"""
await page('resumeElicitation')('edit-v1');
await settle();
assert.deepEqual(shown(), V1_SHOWN);
assert.equal(editor().value, 'saved: true\n');
editor().value = 'kept: typed\n';
lateLatest.resolve(); lateVersioned.resolve();
await settle();
assert.deepEqual(shown(), V1_SHOWN, 'a reply for the latest must not replace version 1');
assert.equal(editor().value, 'kept: typed\n', 'nor the editor\'s text');
assert.equal(fileSelect().value, 'theory.yaml');
""",
        before_load=r"""
const lateLatest = hold('/elicitation/workflows/three-layer-study');
const lateVersioned = hold('/elicitation/workflows/three-layer-study?version=2');
""",
    )


# --- Criterion 6: a session action still loads the editor from its reply -------------


def test_a_saved_edit_after_the_reply_loads_the_editor_from_the_returned_session() -> None:
    """Pin: saveDraftEdit replaces the editor with what the server accepted."""
    _run(
        r"""
page('renderElicitation')(SESSIONS['new']);
await settle();
const pending = hold('/elicitation/workflows/three-layer-study?version=1');
await page('resumeElicitation')('edit-v1');
await settle();
pending.resolve();
await settle();
assert.deepEqual(shown(), V1_SHOWN);
editor().value = 'hand-edit: send-me\n';
const accepted = {...SESSIONS['edit-v1'], version:2, base_specification_version:2,
  editable_sections:{'theory.yaml':'accepted: true\n'}};
const edit = hold('/elicitation/sessions/edit-v1/edit');
const saving = page('saveDraftEdit')();
await settle();
edit.resolve({status:200, body:accepted});
await saving;
await settle();
assert.equal(editor().value, 'accepted: true\n', 'the editor shows what the server accepted');
assert.equal(fileSelect().value, 'theory.yaml');
assert.deepEqual(shown(), V1_SHOWN);
"""
    )
