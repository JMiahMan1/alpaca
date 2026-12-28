"""Test that each TV template includes the shared TV end-game menu module
and that the main card is hidden while the confirmation is shown.
"""

import shutil
import subprocess
from pathlib import Path

import pytest

TEMPLATES = [
    "checkers_tv.html",
    "jubilee_tv.html",
    "party_tv.html",
]


def test_tv_templates_include_shared_module():
    """Each TV template must include the shared TV end-menu module."""
    for template in TEMPLATES:
        path = Path("arcade") / "templates" / template
        with open(path, encoding="utf-8") as f:
            content = f.read()
            assert '<script src="/static/tv_end_menu.js"></script>' in content, \
                f"{template} missing shared TV end-menu module script"


def test_tv_templates_have_end_path_config():
    """Each TV template should configure its own endPath in TVEndMenu.init."""
    expected_end_paths = {
        "checkers_tv.html": 'ROOM + "/end"',
        "jubilee_tv.html": 'encodeURIComponent(PINNED) + "/end"',
        "party_tv.html": 'encodeURIComponent(code) + "/end"',
    }
    for template in TEMPLATES:
        path = Path("arcade") / "templates" / template
        with open(path, encoding="utf-8") as f:
            content = f.read()
            assert expected_end_paths[template] in content, \
                f"{template} missing endPath configuration"


def test_tv_templates_hide_main_card_while_confirming():
    """The main card (#tv-end-main) must be hidden while confirmation is shown.

    This is a JS-level check: it runs tv_end_menu.js against a stub DOM,
    opens the menu, chooses 'End the game', and asserts main.hidden is true
    while the confirmation is visible. Then it chooses 'No' and asserts the
    reverse. A duplicated-card regression (both cards visible at once) fails.
    """
    node = shutil.which("node")
    if not node:
        pytest.skip("node required for JS-level tv_end_menu check")

    js = r"""
"use strict";
var elements = {};
function makeEl(id) {
  return {
    id: id, hidden: false, innerHTML: "", _list: null,
    querySelector: function(sel) {
      if (sel === ".tv-end-list") {
        if (!this._list) { this._list = makeEl(id + "-list"); }
        return this._list;
      }
      return null;
    },
    getAttribute: function(name) { return this._attrs ? this._attrs[name] : undefined; },
    setAttribute: function(name, val) { if (!this._attrs) this._attrs = {}; this._attrs[name] = val; },
    _attrs: {}, onclick: null
  };
}
function getEl(id) { if (!elements[id]) elements[id] = makeEl(id); return elements[id]; }
var menu = getEl("tv-end-menu");
var main = getEl("tv-end-main");
var confirmBox = getEl("tv-end-confirm");
menu.hidden = true;
confirmBox.hidden = true;
main.querySelector(".tv-end-list");
confirmBox.querySelector(".tv-end-list");
global.window = global;
global._lastOpts = [];
global.document = {
  getElementById: getEl,
  querySelectorAll: function(sel) {
    var results = [];
    function parseOpts(container) {
      var list = container._list;
      var html = list ? list.innerHTML : "";
      var re = /data-act="([^"]+)"/g;
      var m;
      while ((m = re.exec(html)) !== null) {
        var el = makeEl("opt-" + m[1] + "-" + results.length);
        el._attrs = {"data-act": m[1]};
        el.getAttribute = function(name) { return this._attrs[name]; };
        results.push(el);
      }
    }
    parseOpts(main);
    parseOpts(confirmBox);
    global._lastOpts = results;
    return results;
  }
};
global.location = { search: "?tv_key=testkey123" };
var stage = {
  $: function(id) { return getEl(id); },
  wake: function() {},
  leave: function() { global._left = true; },
  xhr: function(method, url, body, cb) { global._xhr = {method:method, url:url, body:body}; if (cb) cb({success:true}); }
};
require(process.argv[1]);
var api = global.window.TVEndMenu.init({ stage: stage, endPath: function() { return "/api/test/rooms/ABC123/end"; } });
var menuEl = getEl("tv-end-menu");
var mainEl = getEl("tv-end-main");
var confirmEl = getEl("tv-end-confirm");
function assert(cond, msg) { if (!cond) { console.error("FAIL: " + msg); process.exit(1); } }
api.open();
assert(!menuEl.hidden, "menu visible after open");
assert(!mainEl.hidden, "main visible after open");
assert(confirmEl.hidden, "confirm hidden after open");
// choose End the game (3rd option)
api.handleKey("down"); api.handleKey("down"); api.handleKey("ok");
assert(mainEl.hidden === true, "main must be hidden while confirm shows");
assert(confirmEl.hidden === false, "confirm must be visible after choosing End");
assert(menuEl.hidden === false, "menu still visible during confirm");
// choose No, keep playing
api.handleKey("ok");
assert(mainEl.hidden === false, "main must be visible after No");
assert(confirmEl.hidden === true, "confirm must be hidden after No");
// confirm Yes ends game
api.handleKey("down"); api.handleKey("down"); api.handleKey("ok");
api.handleKey("right"); api.handleKey("ok");
assert(global._xhr && global._xhr.url === "/api/test/rooms/ABC123/end", "end endpoint called");
assert(global._xhr.body.tv_key === "testkey123", "tv_key sent");
assert(global._left === true, "left after end");
console.log("OK");
"""
    result = subprocess.run(
        [node, "-e", js, str(Path("arcade/static/tv_end_menu.js").resolve())],
        capture_output=True, text=True, timeout=30,
    )
    assert result.returncode == 0, f"JS check failed:\nstdout: {result.stdout}\nstderr: {result.stderr}"


def test_tv_end_menu_module_exists():
    """The shared TV end-game menu module must exist."""
    assert (Path("arcade") / "static" / "tv_end_menu.js").is_file(), \
        "arcade/static/tv_end_menu.js missing"


def test_tv_end_menu_module_handles_pointer_clicks():
    """The shared module must wire click handlers to all menu options.

    JS-level check: loads module in stub DOM, opens menu, then simulates a
    click on the option whose data-act is "end" and asserts the confirmation
    card is shown (main hidden, confirm visible).
    """
    node = shutil.which("node")
    if not node:
        pytest.skip("node required for JS-level tv_end_menu check")

    js = r"""
"use strict";
var elements = {};
function makeEl(id) {
  return {
    id: id, hidden: false, innerHTML: "", _list: null,
    querySelector: function(sel) {
      if (sel === ".tv-end-list") {
        if (!this._list) { this._list = makeEl(id + "-list"); }
        return this._list;
      }
      return null;
    },
    getAttribute: function(name) { return this._attrs ? this._attrs[name] : undefined; },
    setAttribute: function(name, val) { if (!this._attrs) this._attrs = {}; this._attrs[name] = val; },
    _attrs: {}, onclick: null
  };
}
function getEl(id) { if (!elements[id]) elements[id] = makeEl(id); return elements[id]; }
var menu = getEl("tv-end-menu");
var main = getEl("tv-end-main");
var confirmBox = getEl("tv-end-confirm");
menu.hidden = true; confirmBox.hidden = true;
main.querySelector(".tv-end-list");
confirmBox.querySelector(".tv-end-list");
global.window = global;
global._lastOpts = [];
global.document = {
  getElementById: getEl,
  querySelectorAll: function(sel) {
    var results = [];
    function parseOpts(container) {
      var list = container._list;
      var html = list ? list.innerHTML : "";
      var re = /data-act="([^"]+)"/g;
      var m;
      while ((m = re.exec(html)) !== null) {
        (function(act){
          var el = makeEl("opt-" + act + "-" + results.length);
          el._attrs = {"data-act": act};
          el.getAttribute = function(name) { return this._attrs[name]; };
          results.push(el);
        })(m[1]);
      }
    }
    parseOpts(main);
    parseOpts(confirmBox);
    global._lastOpts = results;
    return results;
  }
};
global.location = { search: "?tv_key=testkey123" };
var stage = {
  $: function(id) { return getEl(id); },
  wake: function() {},
  leave: function() { global._left = true; },
  xhr: function(method, url, body, cb) { global._xhr = {method:method, url:url, body:body}; if (cb) cb({success:true}); }
};
require(process.argv[1]);
var api = global.window.TVEndMenu.init({ stage: stage, endPath: function() { return "/api/test/rooms/ABC123/end"; } });
var menuEl = getEl("tv-end-menu");
var mainEl = getEl("tv-end-main");
var confirmEl = getEl("tv-end-confirm");
function assert(cond, msg) { if (!cond) { console.error("FAIL: " + msg); process.exit(1); } }
api.open();
// Simulate pointer click on the "end" option (use opts wired by render())
var opts = global._lastOpts;
var clickedEnd = false;
for (var i = 0; i < opts.length; i++) {
  if (opts[i].getAttribute("data-act") === "end" && opts[i].onclick) {
    opts[i].onclick();
    clickedEnd = true;
    break;
  }
}
assert(clickedEnd, "end option with onclick found and clicked");
assert(mainEl.hidden === true, "main must be hidden after clicking End");
assert(confirmEl.hidden === false, "confirm must be visible after clicking End");
// Click No (opts were refreshed by render() inside actOn)
opts = global._lastOpts;
var clickedNo = false;
for (var i = 0; i < opts.length; i++) {
  if (opts[i].getAttribute("data-act") === "no" && opts[i].onclick) {
    opts[i].onclick();
    clickedNo = true;
    break;
  }
}
assert(clickedNo, "no option with onclick found and clicked");
assert(mainEl.hidden === false, "main visible after clicking No");
assert(confirmEl.hidden === true, "confirm hidden after clicking No");
console.log("OK");
"""
    result = subprocess.run(
        [node, "-e", js, str(Path("arcade/static/tv_end_menu.js").resolve())],
        capture_output=True, text=True, timeout=30,
    )
    assert result.returncode == 0, f"JS click check failed:\nstdout: {result.stdout}\nstderr: {result.stderr}"


def test_tv_end_menu_module_is_imported_by_templates():
    """All TV templates must import the shared module."""
    for template in TEMPLATES:
        path = Path("arcade") / "templates" / template
        with open(path, encoding="utf-8") as f:
            content = f.read()
            # The shared module is imported via script tag, but we verify it's present
            assert '<script src="/static/tv_end_menu.js"></script>' in content, \
                f"{template} missing TV end-menu script tag"


def test_checkers_tv_menu_leave_wires_out():
    """Checkers TV must route menu leave through out() so it POSTs /leave first."""
    content = (Path("arcade/templates/checkers_tv.html")).read_text(encoding="utf-8")
    assert "onLeave" in content, "checkers_tv.html must pass onLeave to TVEndMenu.init"
    assert "out()" in content, "checkers_tv.html must call out() for leave"


def test_no_duplicated_menu_logic_in_templates():
    """The three TV templates must not contain leftover copies of menu logic.

    The menu was extracted into arcade/static/tv_end_menu.js; duplicated
    menuRender/menuKey functions in templates cause drift.
    """
    forbidden = ["menuRender", "jbMenuRender", "pwMenuRender", "menuKey"]
    for template in TEMPLATES:
        path = Path("arcade") / "templates" / template
        with open(path, encoding="utf-8") as f:
            content = f.read()
        for token in forbidden:
            assert token not in content, \
                f"{template} still contains duplicated menu logic: {token}"


def test_tv_end_menu_leave_uses_onleave_callback():
    """When onLeave is provided, Back-to-games must call it (not S.leave directly).

    This protects the Checkers TV leave path, which must POST /leave before leaving.
    """
    node = shutil.which("node")
    if not node:
        pytest.skip("node required for JS-level tv_end_menu check")

    js = r"""
"use strict";
var elements = {};
function makeEl(id) {
  return { id:id, hidden:false, innerHTML:"", _list:null,
    querySelector: function(sel) { if (sel === ".tv-end-list") { if (!this._list) { this._list = makeEl(id+"-list"); } return this._list; } return null; },
    getAttribute: function(name) { return this._attrs ? this._attrs[name] : undefined; },
    setAttribute: function(name, val) { if (!this._attrs) this._attrs = {}; this._attrs[name] = val; },
    _attrs: {}, onclick: null };
}
function getEl(id) { if (!elements[id]) elements[id] = makeEl(id); return elements[id]; }
var menu = getEl("tv-end-menu"); var main = getEl("tv-end-main"); var confirmBox = getEl("tv-end-confirm");
menu.hidden = true; confirmBox.hidden = true;
main.querySelector(".tv-end-list"); confirmBox.querySelector(".tv-end-list");
global.window = global; global._lastOpts = [];
global.document = { getElementById: getEl, querySelectorAll: function(sel) {
  var results = []; function parseOpts(container) { var list = container._list; var html = list ? list.innerHTML : ""; var re = /data-act="([^"]+)"/g; var m;
    while ((m = re.exec(html)) !== null) { (function(act){ var el = makeEl("opt-"+act+"-"+results.length); el._attrs = {"data-act": act}; el.getAttribute = function(name){ return this._attrs[name]; }; results.push(el); })(m[1]); } }
  parseOpts(main); parseOpts(confirmBox); global._lastOpts = results; return results; } };
global.location = { search: "?tv_key=testkey123" };
var stage = { $: function(id){ return getEl(id); }, wake:function(){}, leave:function(){ global._left = true; }, xhr:function(m,u,b,cb){ global._xhr={m:m,u:u,b:b}; if(cb) cb({success:true}); } };
require(process.argv[1]);
var api = global.window.TVEndMenu.init({ stage: stage, endPath: function(){ return "/api/test/rooms/ABC123/end"; }, onLeave: function(){ global._onLeave = true; } });
function assert(cond,msg){ if(!cond){ console.error("FAIL: "+msg); process.exit(1); } }
api.open();
api.handleKey("down"); // Back to the games
api.handleKey("ok");
assert(global._onLeave === true, "onLeave callback should be called");
assert(global._left !== true, "S.leave should not be called directly when onLeave is provided");
console.log("OK");
"""
    result = subprocess.run(
        [node, "-e", js, str(Path("arcade/static/tv_end_menu.js").resolve())],
        capture_output=True, text=True, timeout=30,
    )
    assert result.returncode == 0, f"JS onLeave check failed:\nstdout: {result.stdout}\nstderr: {result.stderr}"



def test_tv_templates_have_main_and_confirm_ids():
    """Each TV template must contain both #tv-end-main and #tv-end-confirm.

    These ids are referenced by tv_end_menu.js render(); a template that
    loses one would throw at runtime while still passing text-only checks.
    """
    required = ["id=\"tv-end-main\"", "id=\"tv-end-confirm\""]
    for template in TEMPLATES:
        path = Path("arcade") / "templates" / template
        with open(path, encoding="utf-8") as f:
            content = f.read()
        for rid in required:
            assert rid in content, f"{template} missing {rid}"
