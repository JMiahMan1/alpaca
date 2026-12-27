"""Tizen TV app support: remote keys, screensaver, and safe fallbacks.

Runs tv_stage.js in a small node harness with pretend tizen/webapis objects.
This covers fixup points 1,5,6 from the Samsung Tizen review.
"""
from __future__ import annotations

import io
import json
import re
import shutil
import subprocess
import tarfile
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
STAGE = ROOT / "arcade" / "static" / "tv_stage.js"
BUILD = ROOT / "scripts" / "build_tizen_app.py"

NODE = shutil.which("node")
needs_node = pytest.mark.skipif(NODE is None, reason="node is not installed")


def _run_node(tmp_path: Path, src: str) -> dict:
    f = tmp_path / "harness.js"
    f.write_text(src, encoding="utf-8")
    out = subprocess.run([NODE, str(f)], capture_output=True, text=True, timeout=30)
    assert out.returncode == 0, out.stdout + "\n" + out.stderr
    line = out.stdout.strip().splitlines()[-1]
    return json.loads(line)


def _base_harness(body: str) -> str:
    # Minimal browser-like globals for tv_stage.js (ES5 IIFE).
    return r"""
const fs = require('fs');
const vm = require('vm');
const stageSrc = fs.readFileSync(process.argv[2], 'utf8');
const result = { registered: [], screensaver: [], exited: 0, messages: [], errors: [] };
const listeners = {};
const intervals = [];
const styleEls = [];
const head = { insertBefore: (el) => styleEls.push(el), firstChild: null };
const document = {
  hidden: false,
  hasFocus: () => true,
  body: { animate: () => ({ onfinish: null }), getElementsByTagName: () => ({ length: 0 }) },
  head,
  documentElement: { className: '', style: {} },
  getElementById: () => null,
  createElement: (tag) => ({ style: {}, className: '', textContent: '', innerHTML: '', setAttribute(){}, appendChild(){}, removeChild(){}, parentNode: null, getBoundingClientRect: () => ({left:0,top:0,width:0,height:0}) }),
  createTextNode: (t) => ({ data: t }),
  addEventListener: (name, fn) => { (listeners[name] = listeners[name] || []).push(fn); },
  removeEventListener: () => {},
};
const window = {
  innerWidth: 1920, innerHeight: 1080,
  screen: { width: 1920, height: 1080 },
  parent: { postMessage: (msg) => result.messages.push(msg) },
  addEventListener: (name, fn) => { (listeners['w:'+name] = listeners['w:'+name] || []).push(fn); },
  removeEventListener: () => {},
  matchMedia: () => ({ matches: false }),
  location: { search: '' },
  navigator: { userAgent: 'Tizen' },
  performance: { now: () => 0 },
  setTimeout: (fn) => { fn(); return 1; },
  clearTimeout: () => {},
  setInterval: (fn) => { intervals.push(fn); return intervals.length; },
  postMessage: () => {},
  document,
};
window.window = window;
window.top = window.parent;
global.window = window;
global.document = document;
global.navigator = window.navigator;
global.location = window.location;
global.setTimeout = window.setTimeout;
global.clearTimeout = window.clearTimeout;
global.setInterval = window.setInterval;
global.performance = window.performance;
global.XMLHttpRequest = function(){ this.open=()=>{}; this.send=()=>{}; this.setRequestHeader=()=>{}; };
global.MutationObserver = function(){ this.observe=()=>{}; };
global.Image = function(){};

// Pretend Samsung Tizen objects.
window.tizen = {
  tvinputdevice: {
    registerKey: function(name) { result.registered.push(name); }
  },
  application: {
    getCurrentApplication: function() {
      return { exit: function() { result.exited += 1; } };
    }
  }
};
window.webapis = {
  appcommon: {
    AppCommonScreenSaverState: { SCREEN_SAVER_ON: 1, SCREEN_SAVER_OFF: 0 },
    setScreenSaver: function(state) { result.screensaver.push(state); }
  }
};

function fireKey(keyCode, key) {
  const e = { keyCode, key: key || '', preventDefault: () => { e.prevented = true; } };
  (listeners['keydown'] || []).forEach(fn => fn(e));
  return e.prevented;
}

try {
""" + body + r"""
} catch (e) {
  result.errors.push(String(e && e.message || e));
}
console.log(JSON.stringify(result));
"""


@needs_node
def test_tizen_keys_registered_and_missing_objects_safe(tmp_path):
    # Missing/throwing tizen/webapis must not break; real objects must be used.
    src = r"""
const fs = require('fs');
const stageSrc = fs.readFileSync(process.argv[2], 'utf8');
function makeEnv(opts) {
  const result = { registered: [], screensaver: [], exited: 0, messages: [], prevented: [] };
  const listeners = {};
  const head = { insertBefore: () => {}, firstChild: null };
  const document = {
    hidden: false, hasFocus: () => true,
    body: { animate: () => ({ onfinish: null }), getElementsByTagName: () => ({ length: 0 }), appendChild: () => {} },
    head, documentElement: { className: '', style: {} },
    getElementById: () => null,
    createElement: () => ({ style: {}, appendChild(){}, setAttribute(){}, getBoundingClientRect:()=>({left:0,top:0,width:0,height:0}) }),
    createTextNode: (t) => ({ data: t }),
    addEventListener: (name, fn) => { (listeners[name] = listeners[name] || []).push(fn); },
  };
  const window = {
    innerWidth: 1920, innerHeight: 1080, screen: { width: 1920, height: 1080 },
    parent: { postMessage: (msg) => result.messages.push(msg) },
    addEventListener: (name, fn) => { (listeners['w:'+name] = listeners['w:'+name] || []).push(fn); },
    matchMedia: () => ({ matches: false }),
    location: { search: '' }, navigator: { userAgent: opts.ua || 'Tizen' },
    performance: { now: () => 0 },
    setTimeout: (fn) => { if (opts.runTimers) fn(); return 1; }, clearTimeout: () => {},
    setInterval: () => 1,
    document,
  };
  window.window = window; window.top = window.parent;
  if (opts.tizen) window.tizen = opts.tizen;
  if (opts.webapis) window.webapis = opts.webapis;
  function fireKey(keyCode, key) {
    const e = { keyCode, key: key || '', preventDefault: () => { result.prevented.push(keyCode || key); } };
    (listeners['keydown'] || []).forEach(fn => fn(e));
    return e;
  }
  const sandbox = { window, document, navigator: window.navigator, location: window.location, screen: window.screen,
    setTimeout: window.setTimeout, clearTimeout: window.clearTimeout, setInterval: window.setInterval,
    performance: window.performance, XMLHttpRequest: function(){ this.open=()=>{}; this.send=()=>{}; this.setRequestHeader=()=>{}; },
    MutationObserver: function(){ this.observe=()=>{}; }, Image: function(){}, console };
  const vm = require('vm');
  vm.runInNewContext(stageSrc, sandbox, { filename: 'tv_stage.js' });
  return { window, result, fireKey, listeners };
}

// Case 1: missing tizen/webapis does not throw.
const missing = makeEnv({ ua: 'Tizen' });
missing.result.noThrowWithoutTizen = true;
missing.result.back10009 = missing.window.TVStage.keyName({ keyCode: 10009, key: '' });
missing.result.goBack = missing.window.TVStage.keyName({ keyCode: 0, key: 'GoBack' });
missing.result.browserBack = missing.window.TVStage.keyName({ keyCode: 0, key: 'BrowserBack' });

// Case 2: throwing tizen/webapis do not break stage.
const throwing = makeEnv({
  ua: 'Tizen',
  tizen: { tvinputdevice: { registerKey: function() { throw new Error('boom'); } }, application: { getCurrentApplication: function() { throw new Error('boom2'); } } },
  webapis: { appcommon: { AppCommonScreenSaverState: { SCREEN_SAVER_OFF: 0, SCREEN_SAVER_ON: 1 }, setScreenSaver: function() { throw new Error('boom3'); } } }
});
throwing.window.TVStage.playing();
throwing.result.noThrowWithThrowingApis = true;

// Case 3: real-ish tizen/webapis.
const registered = [];
const screensaver = [];
let exited = 0;
const env = makeEnv({
  ua: 'Tizen',
  tizen: {
    tvinputdevice: { registerKey: function(name) { registered.push(name); } },
    application: { getCurrentApplication: function() { return { exit: function() { exited++; } }; } }
  },
  webapis: {
    appcommon: { AppCommonScreenSaverState: { SCREEN_SAVER_OFF: 0, SCREEN_SAVER_ON: 1 }, setScreenSaver: function(s) { screensaver.push(s); } }
  }
});
env.result.registered = registered;
env.result.back10009 = env.window.TVStage.keyName({ keyCode: 10009, key: '' });
env.result.goBack = env.window.TVStage.keyName({ keyCode: 0, key: 'GoBack' });

// Back from a game page: never closes the app. Leaving a room and the end of a game alike only go back.
// Simulate: a game page handles the first back itself, then leaves the rest to the shared fallback.
env.window.TVStage.onKey(function(name) {
  // First back is consumed by the game (e.g. goes from game screen to list)
  if (name === 'back' && !env.result.gameHandledOnce) { env.result.gameHandledOnce = true; return true; }
  return false;
});
// First back: handled by the game.
env.fireKey(10009, '');
env.result.exitedAfterGameBack = exited;
env.result.messagesAfterGameBack = env.result.messages.slice();
// Second back: not handled by the game. A game page is on screen, so it only asks to go back.
env.fireKey(10009, '');
env.result.exitedAfterSecondBack = exited;
env.result.messagesAfterSecondBack = env.result.messages.slice();

// The same for the helpers a game page calls: leaving a room and the end of a game.
env.window.TVStage.leave();
env.result.exitedAfterLeave = exited;
env.result.messagesAfterLeave = env.result.messages.slice();

// The app's first page: Back that it leaves unused closes the app, exactly once.
env.window.TVStage.isFirstPage();
env.fireKey(10009, '');
env.result.exitedAfterFirstPageBack = exited;
env.result.messagesAfterFirstPageBack = env.result.messages.slice();

// Screensaver: playing() turns off, leaving/resting turns on again.
env.window.TVStage.playing();
env.window.TVStage.playing(); // no-op within 30s window but should not throw
env.result.screensaverAfterPlaying = screensaver.slice();
env.window.TVStage.leave();
env.result.screensaverAfterLeave = screensaver.slice();

console.log(JSON.stringify({ missing: missing.result, throwing: throwing.result, env: env.result }));
"""
    out = _run_node_with_args(tmp_path, src, [str(STAGE)])
    missing = out["missing"]
    assert missing["noThrowWithoutTizen"] is True
    assert missing["back10009"] == "back"
    assert missing["goBack"] == "back"
    assert missing["browserBack"] == "back"

    throwing = out["throwing"]
    assert throwing["noThrowWithThrowingApis"] is True

    env = out["env"]
    assert env["registered"] == ["MediaPlay", "MediaPause", "ColorF0Red", "ColorF1Green", "ColorF2Yellow", "ColorF3Blue"]
    assert env["back10009"] == "back"
    assert env["goBack"] == "back"
    # first back consumed by game, no exit
    assert env["exitedAfterGameBack"] == 0
    # a game page is still on screen: the next back only asks to go back, never closes the app
    assert env["exitedAfterSecondBack"] == 0
    assert {"familyGames": "back"} in env["messagesAfterSecondBack"]
    # leaving a room and the end of a game never close the app either
    assert env["exitedAfterLeave"] == 0
    assert {"familyGames": "back"} in env["messagesAfterLeave"]
    # only the app's own first page closes it, and it does so exactly once
    assert env["exitedAfterFirstPageBack"] == 1
    # screensaver turned off in a game and on again after leaving
    assert 0 in env["screensaverAfterPlaying"]
    assert env["screensaverAfterLeave"][-1] == 1
    assert env["screensaverAfterLeave"].index(0) < len(env["screensaverAfterLeave"]) - 1


def _run_node_with_args(tmp_path: Path, src: str, args: list[str]) -> dict:
    f = tmp_path / "harness.js"
    f.write_text(src, encoding="utf-8")
    out = subprocess.run([NODE, str(f), *args], capture_output=True, text=True, timeout=30)
    assert out.returncode == 0, out.stdout + "\n" + out.stderr
    line = out.stdout.strip().splitlines()[-1]
    return json.loads(line)


def test_tizen_and_webos_share_the_drawn_icon(tmp_path):
    import sys

    scripts = ROOT / "scripts"
    sys.path.insert(0, str(scripts))
    from app_icon import draw_icon

    out = io.BytesIO()
    draw_icon(80).save(out, format="PNG")
    expected = out.getvalue()

    for builder in ("build_tizen_app.py", "build_webos_app.py"):
        src = (scripts / builder).read_text(encoding="utf-8")
        assert "from app_icon import draw_icon" in src
        assert "def _draw_icon" not in src

    dest = tmp_path / "pkg"
    for builder in ("build_tizen_app.py", "build_webos_app.py"):
        run = subprocess.run(
            [sys.executable, str(scripts / builder), "http://10.0.0.5:5000", str(dest)],
            capture_output=True, text=True, timeout=60,
        )
        assert run.returncode == 0, run.stdout + "\n" + run.stderr

    with zipfile.ZipFile(dest / "family-games.wgt") as zf:
        assert zf.read("icon.png") == expected
    # The .ipk is an ar archive of gzip-compressed tar members.
    ipk = (dest / "family-games.ipk").read_bytes()
    pos = 8  # skip the ar magic
    data_tar = None
    while pos + 60 <= len(ipk):
        name = ipk[pos:pos + 16].decode("ascii").strip()
        size = int(ipk[pos + 48:pos + 58].decode("ascii").strip())
        body = ipk[pos + 60:pos + 60 + size]
        if name.startswith("data.tar.gz"):
            data_tar = body
            break
        pos += 60 + size + (size % 2)
    assert data_tar is not None
    with tarfile.open(fileobj=io.BytesIO(data_tar), mode="r:gz") as tf:
        member = next(m for m in tf.getmembers() if m.name.endswith("/icon.png"))
        assert tf.extractfile(member).read() == expected


def test_tizen_index_back_and_build_paths(tmp_path):
    import os
    import sys
    import zipfile

    script = ROOT / "scripts" / "build_tizen_app.py"
    src = script.read_text(encoding="utf-8")
    assert "tempfile.mkdtemp" not in src
    assert '.tmp" / "tizen-build"' in src
    assert "TIZEN_SERVER_ADDR" in src
    assert '"Usage: build_tizen_app.py <https address> <folder>"' in src

    env = os.environ.copy()
    env["TIZEN_SERVER_ADDR"] = "http://10.0.0.5:5000"
    env.pop("WEBOS_SERVER_ADDR", None)
    dest = tmp_path / "wgt"
    run = subprocess.run([sys.executable, str(script), str(dest)],
                         capture_output=True, text=True, env=env, timeout=60)
    assert run.returncode == 0, run.stdout + "\n" + run.stderr
    assert "Server address from TIZEN_SERVER_ADDR" in run.stdout
    assert not (ROOT / ".tmp" / "tizen-build").exists()

    with zipfile.ZipFile(dest / "family-games.wgt") as zf:
        index = zf.read("index.html").decode("utf-8")
    assert 'e.keyCode === 461 || e.keyCode === 10009' in index
    assert 'e.key === "GoBack" || e.key === "BrowserBack"' in index
    assert "window.tizen.application.getCurrentApplication().exit()" in index
    assert '"http://10.0.0.5:5000"' in index

    # Only {familyGames:'exit'} closes the app; {familyGames:'back'} returns
    # to /tv-home instead, honouring the split in tv_stage.js end to end.
    assert 'if (event.data.familyGames === "exit")' in index
    assert 'event.data.familyGames === "back"' in index
    assert "target = HOME" in index

    # Output folder argument works without any environment variable.
    env.pop("TIZEN_SERVER_ADDR", None)
    dest2 = tmp_path / "wgt2"
    run2 = subprocess.run([sys.executable, str(script), "http://10.0.0.6:5000", str(dest2)],
                          capture_output=True, text=True, env=env, timeout=60)
    assert run2.returncode == 0, run2.stdout + "\n" + run2.stderr
    assert "Server address from build-time argument" in run2.stdout
    assert (dest / "family-games.wgt").read_bytes() != (dest2 / "family-games.wgt").read_bytes()


def _extract_index_html(package: Path) -> str:
    """Read index.html from a built .wgt (ZIP) or .ipk (ar of gzip tar)."""
    if package.suffix == ".wgt":
        with zipfile.ZipFile(package) as zf:
            return zf.read("index.html").decode("utf-8")
    data_tar = None
    pos = 8  # skip the ar magic
    while pos + 60 <= len(package.read_bytes()):
        raw = package.read_bytes()
        name = raw[pos:pos + 16].decode("ascii").strip()
        size = int(raw[pos + 48:pos + 58].decode("ascii").strip())
        body = raw[pos + 60:pos + 60 + size]
        if name.startswith("data.tar.gz"):
            data_tar = body
            break
        pos += 60 + size + (size % 2)
    assert data_tar is not None
    import tarfile
    with tarfile.open(fileobj=io.BytesIO(data_tar), mode="r:gz") as tf:
        member = next(m for m in tf.getmembers() if m.name.endswith("/index.html"))
        return tf.extractfile(member).read().decode("utf-8")


def _index_script(html: str) -> str:
    """The app page's own script; the one before it is Samsung's, loaded from the TV."""
    return re.search(r"<script>(.*?)</script>", html, re.S).group(1)


def _run_index_message_handler(tmp_path: Path, script_src: str, server_addr: str,
                               with_tizen: bool) -> dict:
    """Run the built index.html script in a DOM-less node harness and drive its
    message listener with synthetic postMessage events, returning exit/close
    counts for 'back', 'exit' and a wrong-origin 'back'."""
    f = tmp_path / "index_harness.js"
    f.write_text(
        r"""
const fs = require('fs');
const vm = require('vm');
const scriptSrc = fs.readFileSync(process.argv[2], 'utf8');
const serverOrigin = process.argv[3];
const withTizen = process.argv[4] === '1';
const result = { backExit: 0, backClose: 0, exitExit: 0, exitClose: 0,
                 wrongOriginBackExit: 0, wrongOriginBackClose: 0 };
let exitCount = 0, closeCount = 0;
const saver = [];
const listeners = {};
function fakeEl() {
  return {
    hidden: false, src: '', focus() {}, textContent: '', classList: {},
    addEventListener() {}, removeEventListener() {}, parentNode: null,
    style: {}, setAttribute() {}
  };
}
const document = {
  hidden: false,
  getElementById: () => fakeEl(),
  querySelector: () => fakeEl(),
  addEventListener: (n, f) => { (listeners[n] = listeners[n] || []).push(f); },
  createElement: () => fakeEl(),
  body: { appendChild() {}, getElementsByTagName: () => ({ length: 0 }) },
  documentElement: { className: '', style: {} }
};
const frame = fakeEl();
frame.addEventListener = () => {};
const window = {
  innerWidth: 1920, innerHeight: 1080,
  document, frame,
  addEventListener: (n, f) => { (listeners[n] = listeners[n] || []).push(f); },
  removeEventListener() {}, postMessage() {},
  location: { search: '' }, navigator: { userAgent: 'Tizen' },
  performance: { now: () => 0 },
  setTimeout: (fn) => { fn(); return 1; },
  clearTimeout() {}, close() { closeCount++; }, origin: serverOrigin,
  top: { postMessage() {} }
};
if (withTizen) {
  window.tizen = {
    application: { getCurrentApplication: () => ({ exit: () => { exitCount++; } }) }
  };
  window.webapis = { appcommon: { AppCommonScreenSaverState: { SCREEN_SAVER_ON: 'on', SCREEN_SAVER_OFF: 'off' },
                                  setScreenSaver: (state) => saver.push(state) } };
}
window.window = window;
global.window = window;
global.document = document;
global.URL = URL;
global.Image = function () { return { onload: null, onerror: null, src: '' }; };
global.setTimeout = window.setTimeout;
global.clearTimeout = window.clearTimeout;
const sandbox = { window, document, URL, Image, setTimeout, clearTimeout,
                  console, module, exports, process, Buffer, require };
vm.runInNewContext(scriptSrc, sandbox, { filename: 'index.html' });
const msgListeners = listeners['message'] || [];
const onMessage = msgListeners[msgListeners.length - 1];
function dispatch(origin, data) {
  const e = { origin, data, preventDefault() {} };
  msgListeners.forEach(fn => fn(e));
}
dispatch(serverOrigin, { familyGames: 'playing' });
result.saver = saver.slice();
dispatch(serverOrigin, { familyGames: 'back' });
result.backExit = exitCount; result.backClose = closeCount;
exitCount = 0; closeCount = 0;
dispatch(serverOrigin, { familyGames: 'exit' });
result.exitExit = exitCount; result.exitClose = closeCount;
exitCount = 0; closeCount = 0;
dispatch('http://evil.example.invalid', { familyGames: 'back' });
result.wrongOriginBackExit = exitCount; result.wrongOriginBackClose = closeCount;
console.log(JSON.stringify(result));
        """,
        encoding="utf-8",
    )
    (tmp_path / "stage_src.js").write_text(script_src, encoding="utf-8")
    out = subprocess.run([NODE, str(f), str(tmp_path / "stage_src.js"), server_addr,
                          "1" if with_tizen else "0"],
                         capture_output=True, text=True, timeout=30)
    assert out.returncode == 0, out.stdout + "\n" + out.stderr
    return json.loads(out.stdout.strip().splitlines()[-1])


@needs_node
def test_tizen_webos_message_handler_back_not_exit(tmp_path):
    """The built app shell must not close on {familyGames:'back'}: only
    {familyGames:'exit'} closes the app, for both Tizen (tizen.exit) and
    webOS (window.close). Messages from a foreign origin are ignored."""
    import sys
    scripts = ROOT / "scripts"

    def build_and_extract(builder, server_addr):
        dest = tmp_path / builder
        run = subprocess.run(
            [sys.executable, str(scripts / builder), server_addr, str(dest)],
            capture_output=True, text=True, timeout=60,
        )
        assert run.returncode == 0, run.stdout + "\n" + run.stderr
        package = dest / ("family-games.wgt" if builder.endswith("tizen_app.py")
                          else "family-games.ipk")
        assert package.exists(), package
        return _extract_index_html(package)

    tizen_index = build_and_extract("build_tizen_app.py", "http://10.0.0.5:5000")
    webos_index = build_and_extract("build_webos_app.py", "http://10.0.0.5:5000")

    for index_html, with_tizen in (
        (tizen_index, True),
        (webos_index, False),
    ):
        script_src = _index_script(index_html)
        res = _run_index_message_handler(tmp_path, script_src,
                                         "http://10.0.0.5:5000", with_tizen)
        # 'back' while a game/target other than /tv-home is shown: never exits.
        assert res["backExit"] == 0, res
        assert res["backClose"] == 0, res
        # 'exit' closes the app exactly once.
        exit_key = "exitExit" if with_tizen else "exitClose"
        assert res[exit_key] == 1, res
        # The harness runs what waits two minutes at once: kept awake, then left to rest again.
        assert res["saver"] == (["off", "on"] if with_tizen else []), res
        # A foreign origin is rejected: no exit/close on 'back'.
        assert res["wrongOriginBackExit"] == 0, res
        assert res["wrongOriginBackClose"] == 0, res


def test_samsung_takes_only_ten_letters_and_digits_as_the_package(tmp_path):
    import sys
    import zipfile
    subprocess.run([sys.executable, str(ROOT / "scripts" / "build_tizen_app.py"), "https://games.example", str(tmp_path)],
                   check=True, capture_output=True, timeout=60)
    config = zipfile.ZipFile(tmp_path / "family-games.wgt").read("config.xml").decode()
    package = re.search(r'<tizen:application id="([^"]+)" package="([^"]+)"', config)
    assert re.fullmatch(r"[0-9A-Za-z]{10}", package[2]) and package[1] == f"{package[2]}.FamilyGames"


def test_the_first_page_also_closes_an_app_from_before_exit():
    stage = STAGE.read_text(encoding="utf-8")
    leaving = stage[stage.index("S.exitApp = function"):]
    leaving = leaving[: leaving.index("\n  };")]
    assert leaving.index('familyGames: "exit"') < leaving.index('familyGames: "back"')
