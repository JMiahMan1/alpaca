"""Jubilee! - back-button and leave protection on the game page.

The confirmation dialog and the guard logic are checked two ways:
statically against the shipped page markup, and behaviourally by running
the guard section of the inline script in Node with a stubbed DOM, the
same way ``tests/test_arcade_frontend.py`` exercises ``arcade.js``.
Nothing here touches the network, so the whole file runs in the hermetic
suite.
"""

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PAGE = (ROOT / "arcade/family_games/jubilee/game.html").read_text()

GUARD_START = "  /* ---------- Back button and leave protection ---------- */"
GUARD_END = "\n  renderTokens();"
END_LEAVE_START = "  tap($('jb-end-leave'), function () {"


def guard_section():
    """The back-button and leave protection block of the inline script."""
    if GUARD_START not in PAGE:
        pytest.fail("game.html is missing the back-button and leave protection section")
    start = PAGE.index(GUARD_START)
    return PAGE[start : PAGE.index(GUARD_END, start)]


def end_leave_section():
    """The finished-match screen's immediate leave handler."""
    if END_LEAVE_START not in PAGE:
        pytest.fail("game.html is missing the finished-match leave handler")
    start = PAGE.index(END_LEAVE_START)
    return PAGE[start : PAGE.index("\n  });", start) + len("\n  });")]

# Stub DOM for the guard section: elements with a class list and focus, a tap
# registry, a recording history, and window/document listeners.
GUARD_PRELUDE = """
const assert = require('node:assert/strict');
const elements = new Map();
function el(id) {
  if (!elements.has(id)) {
    const classes = new Set();
    elements.set(id, {
      id, textContent: '', classes,
      classList: {
        add: c => classes.add(c),
        remove: c => classes.delete(c),
        contains: c => classes.has(c),
      },
      focused: false,
      focus() { this.focused = true; document.activeElement = this; },
    });
  }
  return elements.get(id);
}
const $ = id => el(id);
const taps = new Map();
const tap = (node, fn) => { taps.set(node.id, fn); };
const state = { code: null, pid: null, room: null };
const left = [];
const leaveToLobby = () => {
  left.push(state.code);
  state.code = null; state.pid = null; state.room = null;
};
const posts = [];
const post = (url, body) => { posts.push([url, body]); return Promise.resolve({}); };
const kit = {};
let kitExitCalls = 0;
const pushes = [];
const backs = [];
const history = {
  pushState: data => { pushes.push(data); },
  back: () => { backs.push(backs.length + 1); },
};
const winListeners = {};
const window = { self: null, top: null, addEventListener: (event, fn) => { winListeners[event] = fn; } };
window.self = window;
window.top = window;
if (__EMBEDDED__) window.top = { host: true };
const docListeners = [];
const document = {
  activeElement: null,
  addEventListener: (event, fn, capture) => { docListeners.push([event, fn, capture]); },
  removeEventListener: (event, fn) => {
    const i = docListeners.findIndex(d => d[0] === event && d[1] === fn);
    if (i !== -1) docListeners.splice(i, 1);
  },
  contains: () => false,
};
const firePop = () => winListeners.popstate({});
const fireBeforeUnload = () => {
  const ev = { prevented: false, returnValue: undefined, preventDefault() { this.prevented = true; } };
  winListeners.beforeunload(ev);
  return ev;
};
const tapId = id => taps.get(id)({ target: el(id) });
const pressEscape = () => {
  for (const [event, fn] of docListeners.slice()) {
    if (event === 'keydown') fn({ key: 'Escape', preventDefault() {}, stopPropagation() {} });
  }
};
const dialogOpen = () => el('jb-exit-confirm').classes.has('show');
"""


def run_node(code, embedded=False):
    node = shutil.which("node")
    if not node:
        pytest.skip("Node.js required for Jubilee back-protection behavior tests")
    prelude = GUARD_PRELUDE.replace("__EMBEDDED__", "true" if embedded else "false")
    script = prelude + "\n" + code
    result = subprocess.run([node, "-e", script], capture_output=True, text=True, timeout=10)
    assert result.returncode == 0, result.stdout + result.stderr


# --------------------------------------------------------------------------
# Static: the shipped page carries the dialog and the gated guard logic.
# --------------------------------------------------------------------------


def test_exit_confirm_dialog_markup_and_accessible_attributes():
    assert '<div id="jb-exit-confirm" role="alertdialog" aria-modal="true"' in PAGE
    assert 'aria-labelledby="jb-exit-title"' in PAGE
    assert 'aria-describedby="jb-exit-msg"' in PAGE
    for frag in ('id="jb-exit-title"', 'id="jb-exit-msg"', 'id="jb-exit-stay"', 'id="jb-exit-go"'):
        assert frag in PAGE, frag
    # Touch-friendly buttons and a visible focus ring in the dialog theme.
    css = PAGE[PAGE.index("#jb-exit-confirm {") : PAGE.index("#jb-exit-confirm .jb-btn:focus-visible")]
    assert "min-height: 44px" in css
    assert "outline: 3px solid var(--gold2)" in PAGE


def test_guard_logic_only_runs_when_standalone():
    assert "var standalone = window.self === window.top;" in PAGE
    block = PAGE[PAGE.index("  if (standalone) {") : PAGE.index("\n  }\n", PAGE.index("  if (standalone) {"))]
    # The history guard and both unload listeners live inside the standalone
    # branch, so an embedded iframe never pushes competing entries.
    assert block.count("history.pushState({ jubileeGuard: true }, '')") == 2
    assert "window.addEventListener('popstate'" in block
    assert "window.addEventListener('beforeunload'" in block
    assert PAGE.count("history.pushState") == 2


def test_beforeunload_asks_only_while_a_match_is_active():
    handler = PAGE[PAGE.index("window.addEventListener('beforeunload'") :]
    handler = handler[: handler.index("\n    });")]
    assert "if (!inActiveRoom()) return;" in handler
    assert "room.status === 'finished'" in handler
    assert "e.preventDefault();" in handler
    assert "e.returnValue = '';" in handler


def test_leave_tap_asks_before_leaving_an_active_room():
    handler = PAGE[PAGE.index("tap($('jb-leave'), function () {") :]
    handler = handler[: handler.index("\n  });")]
    assert "if (inActiveRoom()) { exitAskOpen(); return; }" in handler


def test_end_leave_stays_immediate_without_a_prompt():
    end_leave = end_leave_section()
    assert "leaveToLobby();" in end_leave
    assert "/leave" in end_leave
    assert "exitAsk" not in end_leave
    assert "jb-exit-confirm" not in end_leave


# --------------------------------------------------------------------------
# Behaviour: the guard section run in Node against a stubbed DOM.
# --------------------------------------------------------------------------


def test_standalone_back_asks_and_keeps_the_guard_on_top():
    run_node(
        guard_section()
        + """
assert.deepEqual(pushes, [{ jubileeGuard: true }]);
firePop();
assert.equal(pushes.length, 2);
assert.ok(dialogOpen(), 'dialog opens on Back');
assert.equal(el('jb-exit-stay').focused, true, 'safe default takes focus');
assert.equal(el('jb-exit-title').textContent, 'Exit Jubilee?');
firePop();
assert.equal(pushes.length, 3);
assert.ok(dialogOpen(), 'a second Back keeps the question up');
pressEscape();
assert.ok(!dialogOpen(), 'Escape dismisses and keeps playing');
assert.equal(docListeners.length, 0, 'the key handler is detached while closed');
firePop();
tapId('jb-exit-confirm');
assert.ok(!dialogOpen(), 'a backdrop tap dismisses');
firePop();
tapId('jb-exit-stay');
assert.ok(!dialogOpen(), 'Keep playing dismisses');
"""
    )


def test_standalone_room_confirm_leaves_the_room_cleanly():
    run_node(
        guard_section()
        + """
state.code = 'AB12'; state.pid = 'p1'; state.room = { status: 'playing' };
firePop();
assert.equal(el('jb-exit-title').textContent, 'Leave this Jubilee game?');
assert.equal(el('jb-exit-msg').textContent, 'Are you sure you want to leave the current game?');
assert.equal(el('jb-exit-go').textContent, 'Leave game');
tapId('jb-exit-go');
assert.ok(!dialogOpen());
assert.deepEqual(left, ['AB12'], 'the seat is freed locally');
assert.deepEqual(posts, [['/api/jubilee/rooms/AB12/leave', { player_id: 'p1' }]]);
"""
    )


def test_standalone_lobby_confirm_steps_off_the_guard_without_asking_twice():
    run_node(
        guard_section()
        + """
firePop();
tapId('jb-exit-go');
assert.deepEqual(backs, [1], 'the confirmed exit steps off the guard entry');
assert.ok(!dialogOpen());
firePop();
assert.deepEqual(backs, [1, 2], 'the popstate handler steps off for real, no second question');
assert.ok(!dialogOpen());
"""
    )


def test_standalone_lobby_confirm_uses_kit_exit_when_present():
    run_node(
        guard_section()
        + """
kit.exit = () => { ++kitExitCalls; };
firePop();
tapId('jb-exit-go');
assert.equal(kitExitCalls, 1);
assert.deepEqual(backs, [], 'no history stepping when the host can close us');
"""
    )


def test_standalone_beforeunload_gates_on_an_active_match():
    run_node(
        guard_section()
        + """
assert.equal(fireBeforeUnload().prevented, false, 'the lobby reloads silently');
state.code = 'AB12'; state.pid = 'p1'; state.room = { status: 'playing' };
const mid = fireBeforeUnload();
assert.equal(mid.prevented, true, 'a mid-match reload asks');
assert.equal(mid.returnValue, '');
state.room = { status: 'finished' };
assert.equal(fireBeforeUnload().prevented, false, 'the finished screen reloads silently');
"""
    )


def test_embedded_pushes_no_history_but_the_leave_tap_still_asks():
    run_node(
        guard_section()
        + """
assert.deepEqual(pushes, [], 'an embedded page never fights the host history');
assert.equal(winListeners.popstate, undefined);
assert.equal(winListeners.beforeunload, undefined);
state.code = 'AB12'; state.pid = 'p1'; state.room = { status: 'playing' };
tapId('jb-leave');
assert.ok(dialogOpen(), 'an accidental Leave tap still asks');
assert.equal(el('jb-exit-title').textContent, 'Leave this Jubilee game?');
tapId('jb-exit-go');
assert.ok(!dialogOpen());
assert.deepEqual(posts, [['/api/jubilee/rooms/AB12/leave', { player_id: 'p1' }]]);
""",
        embedded=True,
    )


def test_end_leave_handler_leaves_immediately():
    run_node(
        "state.code = 'AB12'; state.pid = 'p1';\n"
        + end_leave_section()
        + """
taps.get('jb-end-leave')({});
assert.deepEqual(left, ['AB12']);
assert.deepEqual(posts, [['/api/jubilee/rooms/AB12/leave', { player_id: 'p1' }]]);
"""
    )
