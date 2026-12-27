"""Behavioral unit tests for the standalone curator review page modules.

The review page is four IIFE modules that attach themselves to ``window``.
Each test loads a module under a minimal DOM shim in Node and asserts the
behaviour of an exported function, so a regression in the real code (not just
its source text) fails the suite. ``node --check`` still guards syntax.
"""

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

# The new modules that replaced the old monolithic curator-review.js.
DIFF_JS = ROOT / "web/static/js/curator-review-diff.js"
PAGE_JS = ROOT / "web/static/js/curator-review-page.js"
EDITOR_JS = ROOT / "web/static/js/curator-review-editor.js"
API_JS = ROOT / "web/static/js/curator-review-api.js"

ALL_MODULES = [DIFF_JS, PAGE_JS, EDITOR_JS, API_JS]

# A minimal DOM shim plus a loader that runs an IIFE module in a fresh V8
# context and hands back its ``window`` object. Built-ins (Object, Array, Math,
# JSON, Date, ...) come from the context; host objects are injected.
_SHIM_AND_LOADER = r"""
const fs = require('fs');
const vm = require('vm');

function makeElement(tag) {
    const el = {
        tagName: String(tag).toUpperCase(),
        className: '',
        textContent: '',
        attributes: {},
        dataset: {},
        children: [],
        style: {},
        setAttribute(k, v) { this.attributes[k] = String(v); },
        getAttribute(k) { return Object.prototype.hasOwnProperty.call(this.attributes, k) ? this.attributes[k] : null; },
        appendChild(c) { this.children.push(c); return c; },
        replaceChildren(...c) { this.children = c; },
        addEventListener() {},
        querySelector() { return null; },
        querySelectorAll() { return []; },
    };
    const set = new Set();
    el.classList = {
        add(...c) { c.forEach(x => set.add(x)); },
        remove(...c) { c.forEach(x => set.delete(x)); },
        contains(c) { return set.has(c); },
        toggle(c, force) {
            if (force === undefined) {
                if (set.has(c)) { set.delete(c); return false; }
                set.add(c); return true;
            }
            if (force) set.add(c); else set.delete(c);
            return !!force;
        },
    };
    return el;
}

function makeDocument() {
    return {
        createElement: makeElement,
        createTextNode: (t) => ({ nodeType: 3, textContent: String(t) }),
        createElementNS: (ns, tag) => makeElement(tag),
        addEventListener() {},
        querySelector() { return null; },
        querySelectorAll() { return []; },
    };
}

function loadModule(path, extraSandbox) {
    const window = {};
    const sandbox = Object.assign({
        window,
        document: makeDocument(),
        CSS: { escape: (s) => String(s) },
        console,
    }, extraSandbox || {});
    vm.createContext(sandbox);
    vm.runInContext(fs.readFileSync(path, 'utf8'), sandbox, { filename: path });
    return { window, sandbox };
}

function assert(cond, msg) {
    if (!cond) { console.error('FAIL: ' + msg); process.exit(1); }
}

function eq(actual, expected, msg) {
    const a = JSON.stringify(actual), e = JSON.stringify(expected);
    if (a !== e) { console.error(`FAIL: ${msg}\n  expected: ${e}\n  actual:   ${a}`); process.exit(1); }
}
"""


def run_node(code):
    """Execute a Node snippet and return (stdout, stderr, returncode)."""
    node = shutil.which("node")
    if not node:
        pytest.skip("Node.js required for curator review frontend tests")
    result = subprocess.run(
        [node, "-e", code],
        capture_output=True,
        text=True,
        timeout=20,
    )
    return result.stdout, result.stderr, result.returncode


def test_node_checks_pass():
    """Every module is present and passes ``node --check`` (syntax validation)."""
    for mod_path in ALL_MODULES:
        assert mod_path.is_file(), f"Missing module {mod_path}"
        out = subprocess.run(
            ["node", "--check", str(mod_path)],
            capture_output=True,
            timeout=5,
        )
        assert out.returncode == 0, f"node --check failed for {mod_path}: {out.stderr}"


def test_diff_module_exports_under_dom_shim():
    """The diff module loads under a DOM shim and exports its public functions."""
    code = _SHIM_AND_LOADER + f"""
    const {{ window }} = loadModule({str(DIFF_JS)!r});
    const D = window.curatorReviewDiff;
    assert(D, 'curatorReviewDiff not attached to window');
    ['escapeHtml', 'createElement', 'createText', 'createCommentElement',
     'createFileDiffElement', 'computeInlineDiff', 'parseRawHunks']
        .forEach(name => assert(typeof D[name] === 'function', `missing export: ${{name}}`));
    """
    _out, err, rc = run_node(code)
    assert rc == 0, f"diff module export check failed: {err}"


def test_create_element_sets_class_text_and_attributes():
    """createElement sets className, textContent, plain/nested attributes and dataset.

    This is brief point 1: the old code wrote an attribute literally called
    "attributes" with "[object Object]", so no button got its type, aria-label
    or data-* and no link got its href.
    """
    code = _SHIM_AND_LOADER + f"""
    const {{ window }} = loadModule({str(DIFF_JS)!r});
    const D = window.curatorReviewDiff;
    const btn = D.createElement('button', 'btn btn-primary', 'Approve', {{
        attributes: {{ type: 'submit', 'aria-label': 'Approve job', 'data-verdict': 'approve' }},
        dataset: {{ file: 'app.py' }},
    }});
    eq(btn.tagName, 'BUTTON', 'tag name');
    eq(btn.className, 'btn btn-primary', 'className');
    eq(btn.textContent, 'Approve', 'textContent');
    eq(btn.attributes.type, 'submit', 'plain attribute type');
    eq(btn.attributes['aria-label'], 'Approve job', 'aria-label attribute');
    eq(btn.attributes['data-verdict'], 'approve', 'data-verdict attribute');
    eq(btn.dataset.file, 'app.py', 'dataset entry');
    // No attribute is ever named "attributes" or holds "[object Object]".
    assert(!('attributes' in btn.attributes), 'must not set an attribute called attributes');
    assert(btn.attributes.type !== '[object Object]', 'attribute values must be strings');

    // A link keeps its href; a textarea keeps its id (other brief point 1 callers).
    const link = D.createElement('a', 'link', 'Back', {{ attributes: {{ href: '/curator/reviews' }} }});
    eq(link.attributes.href, '/curator/reviews', 'href attribute');
    const ta = D.createElement('textarea', 'input', '', {{ attributes: {{ id: 'box', rows: '3' }} }});
    eq(ta.attributes.id, 'box', 'id attribute');
    eq(ta.attributes.rows, '3', 'rows attribute');
    """
    _out, err, rc = run_node(code)
    assert rc == 0, f"createElement behavioural test failed: {err}"


def test_parse_raw_hunks_structures_lines():
    """parseRawHunks turns raw "+/-/ context" strings into typed, numbered lines."""
    code = _SHIM_AND_LOADER + f"""
    const {{ window }} = loadModule({str(DIFF_JS)!r});
    const D = window.curatorReviewDiff;
    const parsed = D.parseRawHunks([{{
        header: '@@ -1,3 +1,4 @@',
        lines: [' context', '-removed', '+added1', '+added2', String.fromCharCode(92) + ' no newline'],
    }}]);
    eq(parsed.length, 1, 'one hunk');
    const lines = parsed[0].lines;
    // The "\\ no newline" marker is dropped.
    eq(lines.length, 4, 'no-newline marker skipped');
    eq(lines[0], {{ type: 'context', old: 1, new: 1, text: 'context' }}, 'context line');
    eq(lines[1], {{ type: 'del', old: 2, new: null, text: 'removed' }}, 'deleted line');
    eq(lines[2], {{ type: 'add', old: null, new: 2, text: 'added1' }}, 'first added line');
    eq(lines[3], {{ type: 'add', old: null, new: 3, text: 'added2' }}, 'second added line');

    // A deletion advances only the old counter; an addition only the new one.
    const p2 = D.parseRawHunks([{{ header: '@@ -10 +20,2 @@', lines: ['-old', '+new1', '+new2'] }}]);
    eq(p2[0].lines[0], {{ type: 'del', old: 10, new: null, text: 'old' }}, 'del keeps old only');
    eq(p2[0].lines[1], {{ type: 'add', old: null, new: 20, text: 'new1' }}, 'add starts new at header');
    eq(p2[0].lines[2], {{ type: 'add', old: null, new: 21, text: 'new2' }}, 'add increments new');

    // Null/empty input is safe.
    eq(D.parseRawHunks(null), [], 'null input');
    eq(D.parseRawHunks([]), [], 'empty input');
    """
    _out, err, rc = run_node(code)
    assert rc == 0, f"parseRawHunks behavioural test failed: {err}"


def test_escape_html_escapes_special_characters():
    """escapeHtml escapes &, <, >, ", and ' so user text cannot inject markup."""
    code = _SHIM_AND_LOADER + f"""
    const {{ window }} = loadModule({str(DIFF_JS)!r});
    const D = window.curatorReviewDiff;
    eq(D.escapeHtml('a<b>&"c'), 'a&lt;b&gt;&amp;&quot;c', 'basic escaping');
    eq(D.escapeHtml("it's"), 'it&#39;s', 'single quote');
    eq(D.escapeHtml(null), '', 'null becomes empty');
    eq(D.escapeHtml(42), '42', 'numbers stringify');
    // Already-escaped-looking input has its ampersand escaped, not double-run.
    eq(D.escapeHtml('&lt;'), '&amp;lt;', 'ampersand escaped once');
    """
    _out, err, rc = run_node(code)
    assert rc == 0, f"escapeHtml behavioural test failed: {err}"


def test_compute_inline_diff_reconstructs_both_sides():
    """computeInlineDiff returns context/add/del parts that rebuild old and new text."""
    code = _SHIM_AND_LOADER + f"""
    const {{ window }} = loadModule({str(DIFF_JS)!r});
    const D = window.curatorReviewDiff;
    const parts = D.computeInlineDiff('hello world', 'hello there');
    assert(Array.isArray(parts), 'returns an array');
    const join = (types) => parts.filter(p => types.includes(p.type)).map(p => p.text).join('');
    eq(join(['context', 'del']), 'hello world', 'context+del rebuilds the old text');
    eq(join(['context', 'add']), 'hello there', 'context+add rebuilds the new text');
    assert(parts.some(p => p.type === 'add' && p.text === 'there'), 'changed word marked added');
    assert(parts.some(p => p.type === 'del' && p.text === 'world'), 'changed word marked removed');

    // Identical text is all context; empty inputs are safe.
    eq(D.computeInlineDiff('same text', 'same text').every(p => p.type === 'context'), true, 'identical is context');
    assert(Array.isArray(D.computeInlineDiff('', '')), 'empty inputs do not throw');
    """
    _out, err, rc = run_node(code)
    assert rc == 0, f"computeInlineDiff behavioural test failed: {err}"


def test_rel_time_formats_relative_age():
    """relTime renders an ISO timestamp as a relative age (extracted from the page).

    relTime lives in the page IIFE and is not exported, so its real source is
    extracted and run under a frozen clock; the assertions are on its output.
    """
    code = _SHIM_AND_LOADER + f"""
    const pageSrc = fs.readFileSync({str(PAGE_JS)!r}, 'utf8');
    const start = pageSrc.indexOf('function relTime(iso)');
    assert(start >= 0, 'relTime not found in the page module');
    let i = pageSrc.indexOf('{{', start);
    let depth = 0, end = -1;
    for (; i < pageSrc.length; i++) {{
        if (pageSrc[i] === '{{') depth++;
        else if (pageSrc[i] === '}}') {{ depth--; if (depth === 0) {{ end = i + 1; break; }} }}
    }}
    assert(end > start, 'could not extract the relTime body');
    const fnSrc = pageSrc.slice(start, end);
    // Freeze the clock inside a fresh context, then define and call relTime.
    const fixed = 1700000000000;
    const ctx = {{ console }};
    vm.createContext(ctx);
    vm.runInContext('Date.now = () => ' + fixed + ';', ctx);
    vm.runInContext(fnSrc + '; globalThis.__relTime = relTime;', ctx);
    const relTime = ctx.__relTime;
    const iso = (msAgo) => new Date(fixed - msAgo).toISOString();
    eq(relTime(''), '', 'empty string');
    eq(relTime('not-a-date'), '', 'invalid date');
    eq(relTime(iso(30 * 1000)), '30s ago', 'seconds');
    eq(relTime(iso(120 * 1000)), '2m ago', 'minutes');
    eq(relTime(iso(2 * 3600 * 1000)), '2h ago', 'hours');
    eq(relTime(iso(2 * 86400 * 1000)), '2d ago', 'days');
    eq(relTime(iso(0)), '0s ago', 'just now');
    """
    _out, err, rc = run_node(code)
    assert rc == 0, f"relTime behavioural test failed: {err}"
