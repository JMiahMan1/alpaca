import json
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
CURATOR_REVIEW_JS = ROOT / "web/static/js/curator-review.js"
INDEX_HTML = ROOT / "web/templates/index.html"


def run_node(code):
    node = shutil.which("node")
    if not node:
        pytest.skip("Node.js required for curator review frontend tests")
    # DOM stand-in pattern (no jsdom needed)
    script = """
const assert = require('node:assert/strict');

// Minimal DOM stand-in
const _DOM = {
    mk(id) {
        const el = {
            id,
            tagName: 'DIV',
            className: '',
            classList: {
                add: function(c) { this.value += ' ' + c; },
                remove: function(c) { this.value = this.value.replace(' ' + c, ''); },
                toggle: function(c, f) { if (f) this.add(c); else this.remove(c); },
                contains: function(c) { return this.value.includes(c); },
                value: ''
            },
            style: {},
            dataset: {},
            attributes: {},
            children: [],
            textContent: '',
            innerHTML: '',
            parentNode: null,
            ownerDocument: null,
            querySelector: function(sel) { return null; },
            querySelectorAll: function(sel) { return []; },
            getElementById: function(id) { return null; },
            createElement: function(tag) { return _DOM.mk(''); },
            createTextNode: function(text) { return { textContent: text }; },
            appendChild: function(child) { this.children.push(child); child.parentNode = this; this.textContent = this.children.map(c => c.textContent || '').join(''); return child; },
            append: function(...nodes) { nodes.forEach(n => this.appendChild(n)); },
            replaceChildren: function(...nodes) { this.children = []; nodes.forEach(n => this.appendChild(n)); },
            remove: function() { if (this.parentNode) this.parentNode.children = this.parentNode.children.filter(c => c !== this); },
            setAttribute: function(name, value) { this.attributes[name] = value; },
            getAttribute: function(name) { return this.attributes[name]; },
            addEventListener: function() {},
            removeEventListener: function() {},
            focus: function() {},
            click: function() {},
        };
        Object.defineProperty(el, 'classList', {
            get: function() { return { value: el.className, add: function(c) { el.className += ' ' + c; }, remove: function(c) { el.className = el.className.replace(' ' + c, ''); }, contains: function(c) { return el.className.includes(c); }, toggle: function(c) { if (el.className.includes(c)) el.className = el.className.replace(' ' + c, ''); else el.className += ' ' + c; } }; }
        });
        return el;
    }
};
const document = _DOM.mk('document');
document.getElementById = function(id) { return this.children.find(c => c.id === id) || null; };
document.querySelector = function(sel) { return this.children[0] || null; };
document.querySelectorAll = function(sel) { return this.children; };
document.createElement = function(tag) { return _DOM.mk(''); };
document.body = _DOM.mk('body');
document.head = _DOM.mk('head');
globalThis.document = document;
globalThis.Node = { ELEMENT_NODE: 1, TEXT_NODE: 3 };
globalThis.Element = function() {};
globalThis.HTMLElement = function() {};
globalThis.HTMLDivElement = function() {};
globalThis.HTMLTextAreaElement = function() {};
globalThis.HTMLButtonElement = function() {};
globalThis.HTMLInputElement = function() {};
globalThis.HTMLSpanElement = function() {};
globalThis.NodeList = function() {};
globalThis.HTMLCollection = function() {};
globalThis.navigator = { clipboard: { writeText: async () => {} } };
globalThis.crypto = { randomUUID: () => 'test-uuid' };
globalThis.setTimeout = (fn, ms) => { fn(); return 1; };
globalThis.clearTimeout = () => {};
globalThis.localStorage = { getItem: () => null, setItem: () => {}, removeItem: () => {} };
globalThis.history = { pushState: () => {}, replaceState: () => {} };
globalThis.window = globalThis;
globalThis.addEventListener = () => {};
globalThis.removeEventListener = () => {};
globalThis.location = { pathname: '/', href: 'http://localhost/' };
globalThis.matchMedia = () => ({ matches: false, addEventListener: () => {}, removeEventListener: () => {} });

""" + f"const c = require({json.dumps(str(CURATOR_REVIEW_JS))});\n" + code + "\n"
    result = subprocess.run([node, "-e", script], capture_output=True, text=True, timeout=15)
    assert result.returncode == 0, result.stdout + result.stderr


def test_escape_html():
    run_node(
        """
assert.equal(c.escapeHtml(''), '');
assert.equal(c.escapeHtml('<script>'), '&lt;script&gt;');
assert.equal(c.escapeHtml('"test"'), '&quot;test&quot;');
assert.equal(c.escapeHtml(\"'test'\"), '&#39;test&#39;');
assert.equal(c.escapeHtml('a&b'), 'a&amp;b');
assert.equal(c.escapeHtml(null), '');
"""
    )


def test_format_duration():
    run_node(
        """
assert.equal(c.formatDuration(45), '45s');
assert.equal(c.formatDuration(720), '12m');
assert.equal(c.formatDuration(3900), '1h 05m');
assert.equal(c.formatDuration(0), '0s');
assert.equal(c.formatDuration(-10), '0s');
"""
    )


def test_rel_time():
    run_node(
        """
const now = Date.now();
const fewSecsAgo = new Date(now - 30000).toISOString();
const fewMinsAgo = new Date(now - 300000).toISOString();
const fewHoursAgo = new Date(now - 10000000).toISOString();
const fewDaysAgo = new Date(now - 100000000).toISOString();
assert.ok(c.relTime(fewSecsAgo).includes('s ago'));
assert.ok(c.relTime(fewMinsAgo).includes('m ago'));
assert.ok(c.relTime(fewHoursAgo).includes('h ago'));
assert.ok(c.relTime(fewDaysAgo).includes('d ago'));
assert.equal(c.relTime(''), '');
assert.equal(c.relTime(null), '');
assert.equal(c.relTime('not-a-date'), '');
"""
    )


def test_review_decision_label():
    run_node(
        """
assert.equal(c.reviewDecisionLabel('approved'), 'Approved');
assert.equal(c.reviewDecisionLabel('accepted'), 'Accepted');
assert.equal(c.reviewDecisionLabel('accepted_with_fixes'), 'Accepted with fixes');
assert.equal(c.reviewDecisionLabel('rejected'), 'Rejected');
assert.equal(c.reviewDecisionLabel('ai_reviewed_committed'), 'AI reviewed & committed');
assert.equal(c.reviewDecisionLabel('committed_and_pushed'), 'Committed & pushed');
assert.equal(c.reviewDecisionLabel('ai_issues_found'), 'AI found issues');
assert.equal(c.reviewDecisionLabel('needs_fixes'), 'Needs fixes');
assert.equal(c.reviewDecisionLabel('unknown'), 'Not reviewed');
assert.equal(c.reviewDecisionLabel(null), 'Not reviewed');
"""
    )


def test_review_decision_class():
    run_node(
        """
assert.equal(c.reviewDecisionClass('approved'), 'curator-ok');
assert.equal(c.reviewDecisionClass('accepted'), 'curator-ok');
assert.equal(c.reviewDecisionClass('ai_reviewed_committed'), 'curator-ok');
assert.equal(c.reviewDecisionClass('committed_and_pushed'), 'curator-ok');
assert.equal(c.reviewDecisionClass('accepted_with_fixes'), 'curator-throttled');
assert.equal(c.reviewDecisionClass('ai_issues_found'), 'curator-throttled');
assert.equal(c.reviewDecisionClass('needs_fixes'), 'curator-throttled');
assert.equal(c.reviewDecisionClass('rejected'), 'curator-bad');
assert.equal(c.reviewDecisionClass('unknown'), 'curator-unknown');
assert.equal(c.reviewDecisionClass(null), 'curator-unknown');
"""
    )


def test_comment_type_class():
    run_node(
        """
assert.equal(c.commentTypeClass('person'), 'curator-comment-human');
assert.equal(c.commentTypeClass('ai'), 'curator-comment-ai');
assert.equal(c.commentTypeClass('unknown'), 'curator-comment-unknown');
"""
    )


def test_comment_type_label():
    run_node(
        """
assert.equal(c.commentTypeLabel('person'), 'Human');
assert.equal(c.commentTypeLabel('ai'), 'AI finding');
assert.equal(c.commentTypeLabel('unknown'), 'Unknown');
"""
    )


def test_severity_class():
    run_node(
        """
assert.equal(c.severityClass('high'), 'curator-severity-high');
assert.equal(c.severityClass('medium'), 'curator-severity-medium');
assert.equal(c.severityClass('low'), 'curator-severity-low');
assert.equal(c.severityClass('unknown'), '');
assert.equal(c.severityClass(null), '');
"""
    )


def test_severity_label():
    run_node(
        """
assert.equal(c.severityLabel('high'), 'High');
assert.equal(c.severityLabel('medium'), 'Medium');
assert.equal(c.severityLabel('low'), 'Low');
assert.equal(c.severityLabel('unknown'), '');
assert.equal(c.severityLabel(null), '');
"""
    )


def test_parse_structured_diff():
    run_node(
        """
const diffData = {
    files: [{
        path: 'src/foo.py',
        old_path: 'src/foo.py',
        status: 'modified',
        additions: 2,
        deletions: 1,
        generated: false,
        too_large: false,
        binary: false,
        hunks: [{
            header: '@@ -1,3 +1,4 @@',
            old_start: 1,
            old_lines: 3,
            new_start: 1,
            new_lines: 4,
            lines: [
                { type: 'context', old: 1, new: 1, text: 'def hello():' },
                { type: 'del', old: 2, new: null, text: '    print("world")' },
                { type: 'add', old: null, new: 2, text: '    print("world!")' },
                { type: 'add', old: null, new: 3, text: '    print("new line")' },
                { type: 'context', old: 3, new: 4, text: '    return 0' }
            ]
        }]
    }]
};
const files = c.parseStructuredDiff(diffData);
assert.equal(files.length, 1);
assert.equal(files[0].path, 'src/foo.py');
assert.equal(files[0].oldPath, 'src/foo.py');
assert.equal(files[0].status, 'modified');
assert.equal(files[0].additions, 2);
assert.equal(files[0].deletions, 1);
assert.equal(files[0].hunks.length, 1);
const hunk = files[0].hunks[0];
assert.equal(hunk.oldStart, 1);
assert.equal(hunk.oldLines, 3);
assert.equal(hunk.newStart, 1);
assert.equal(hunk.newLines, 4);
assert.equal(hunk.lines.length, 5);
assert.equal(hunk.lines[0].type, 'context');
assert.equal(hunk.lines[1].type, 'del');
assert.equal(hunk.lines[2].type, 'add');
assert.equal(hunk.lines[3].type, 'add');
assert.equal(hunk.lines[4].type, 'context');
"""
    )


def test_parse_structured_diff_multiple_files():
    run_node(
        """
const diffData = {
    files: [
        { path: 'src/a.py', old_path: 'src/a.py', status: 'modified', additions: 1, deletions: 1, hunks: [{ header: '@@ -1 +1 @@', old_start: 1, old_lines: 1, new_start: 1, new_lines: 1, lines: [{ type: 'del', old: 1, new: null, text: 'old' }, { type: 'add', old: null, new: 1, text: 'new' }] }] },
        { path: 'src/b.py', old_path: 'src/b.py', status: 'modified', additions: 1, deletions: 1, hunks: [{ header: '@@ -1 +1 @@', old_start: 1, old_lines: 1, new_start: 1, new_lines: 1, lines: [{ type: 'del', old: 1, new: null, text: 'foo' }, { type: 'add', old: null, new: 1, text: 'bar' }] }] }
    ]
};
const files = c.parseStructuredDiff(diffData);
assert.equal(files.length, 2);
assert.equal(files[0].path, 'src/a.py');
assert.equal(files[1].path, 'src/b.py');
"""
    )


def test_parse_structured_diff_empty():
    run_node(
        """
assert.deepEqual(c.parseStructuredDiff(null), []);
assert.deepEqual(c.parseStructuredDiff({}), []);
assert.deepEqual(c.parseStructuredDiff({ files: [] }), []);
"""
    )


def test_create_review_queue_item_element():
    """Test the DOM-based createReviewQueueItemElement function using DOM stand-in."""
    run_node(
        """
const review = {
    job_id: 'job_123',
    title: 'Fix the bug',
    why: 'Tests failing',
    question: 'Should we merge?',
    additions: 10,
    deletions: 5,
    updated_at: new Date(Date.now() - 3600000).toISOString(),
};
const el = c.createReviewQueueItemElement(review);
assert.ok(el instanceof Object);
assert.equal(el.dataset.reviewJob, 'job_123');
assert.ok(el.textContent.includes('Fix the bug'));
assert.ok(el.textContent.includes('Tests failing'));
assert.ok(el.textContent.includes('Should we merge?'));
assert.ok(el.textContent.includes('+10 -5'));
// Check children structure
assert.ok(el.children.length >= 4);
const titles = el.children.filter(c => c.className && c.className.includes('curator-review-queue-title'));
const whys = el.children.filter(c => c.className && c.className.includes('curator-review-queue-why'));
const questions = el.children.filter(c => c.className && c.className.includes('curator-review-queue-question'));
const metas = el.children.filter(c => c.className && c.className.includes('curator-review-queue-meta'));
assert.ok(titles.length > 0);
assert.ok(whys.length > 0);
assert.ok(questions.length > 0);
assert.ok(metas.length > 0);
"""
    )


def test_create_review_queue_item_element_minimal():
    """Test the DOM-based function with minimal review data."""
    run_node(
        """
const review = { job_id: 'job_1', title: 'Test' };
const el = c.createReviewQueueItemElement(review);
assert.ok(el instanceof Object);
assert.equal(el.dataset.reviewJob, 'job_1');
assert.ok(el.textContent.includes('Test'));
// Check children structure
assert.ok(el.children.length >= 1);
const titles = el.children.filter(c => c.className && c.className.includes('curator-review-queue-title'));
assert.ok(titles.length > 0);
"""
    )


def test_compute_diff_insert():
    run_node(
        """
const oldText = 'line1\\nline2\\nline3';
const newText = 'line1\\nline2\\nnew line\\nline3';
const diff = c.computeDiff(oldText, newText);
assert.equal(diff.length, 4);
assert.equal(diff[0].type, 'context');
assert.equal(diff[1].type, 'context');
assert.equal(diff[2].type, 'add');
assert.equal(diff[2].text, 'new line');
assert.equal(diff[3].type, 'context');
"""
    )


def test_compute_diff_delete():
    run_node(
        """
const oldText = 'line1\\nline2\\nline3';
const newText = 'line1\\nline3';
const diff = c.computeDiff(oldText, newText);
assert.equal(diff.length, 3);
assert.equal(diff[0].type, 'context');
assert.equal(diff[1].type, 'del');
assert.equal(diff[1].text, 'line2');
assert.equal(diff[2].type, 'context');
"""
    )


def test_compute_diff_change():
    run_node(
        """
const oldText = 'line1\\nline2\\nline3';
const newText = 'line1\\nchanged\\nline3';
const diff = c.computeDiff(oldText, newText);
assert.equal(diff.length, 4);
assert.equal(diff[0].type, 'context');
assert.equal(diff[1].type, 'del');
assert.equal(diff[1].text, 'line2');
assert.equal(diff[2].type, 'add');
assert.equal(diff[2].text, 'changed');
assert.equal(diff[3].type, 'context');
"""
    )


def test_compute_diff_insert_at_start():
    run_node(
        """
const oldText = 'line1\\nline2';
const newText = 'new first\\nline1\\nline2';
const diff = c.computeDiff(oldText, newText);
assert.equal(diff.length, 3);
assert.equal(diff[0].type, 'add');
assert.equal(diff[0].text, 'new first');
assert.equal(diff[1].type, 'context');
assert.equal(diff[2].type, 'context');
"""
    )


def test_compute_diff_insert_at_end():
    run_node(
        """
const oldText = 'line1\\nline2';
const newText = 'line1\\nline2\\nnew last';
const diff = c.computeDiff(oldText, newText);
assert.equal(diff.length, 3);
assert.equal(diff[0].type, 'context');
assert.equal(diff[1].type, 'context');
assert.equal(diff[2].type, 'add');
assert.equal(diff[2].text, 'new last');
"""
    )


def test_compute_diff_equal_texts():
    run_node(
        """
const text = 'line1\\nline2\\nline3';
const diff = c.computeDiff(text, text);
assert.equal(diff.length, 3);
assert.equal(diff[0].type, 'context');
assert.equal(diff[0].text, 'line1');
assert.equal(diff[1].type, 'context');
assert.equal(diff[2].type, 'context');
"""
    )


def test_compute_diff_over_limit():
    run_node(
        """
const lines = Array(c.COMPUTE_DIFF_MAX_LINES + 1).fill('line');
const oldText = lines.join('\\n');
const newText = 'different\\n' + oldText;
const diff = c.computeDiff(oldText, newText);
assert.equal(diff.length, 1);
assert.equal(diff[0].type, 'error');
assert.ok(diff[0].text.includes('Diff too large'));
"""
    )


def test_curator_review_view_markup_has_required_ids():
    html = INDEX_HTML.read_text()
    start = html.index('id="view-curator-review"')
    end = html.index('id="view-image-studio"', start)
    block = html[start:end]
    for token in [
        "curator-review-tabs",
        "curator-review-tab-content",
        "curator-review-verdict-bar",
        "curator-review-back",
        "curator-review-loading",
        "curator-review-status",
        "curator-review-job-meta",
        "curator-review-brief-text",
        "curator-review-queue",
    ]:
        assert token in block, token


def test_curator_review_view_has_subtabs():
    html = INDEX_HTML.read_text()
    start = html.index('id="view-curator-review"')
    end = html.index('id="view-image-studio"', start)
    block = html[start:end]
    assert 'id="curator-review-tabs"' in block


def test_curator_review_js_renders_subtabs():
    js = CURATOR_REVIEW_JS.read_text()
    assert 'dataset: { tab:' in js
    assert "'changes'" in js
    assert "'commits'" in js
    assert "'conversation'" in js


def test_curator_review_view_has_verdict_bar():
    html = INDEX_HTML.read_text()
    start = html.index('id="view-curator-review"')
    end = html.index('id="view-image-studio"', start)
    block = html[start:end]
    assert 'id="curator-review-verdict-bar"' in block


def test_curator_review_js_renders_verdict_buttons():
    js = CURATOR_REVIEW_JS.read_text()
    assert "dataset: { verdict: 'approve' }" in js
    assert "dataset: { verdict: 'change_myself' }" in js
    assert "dataset: { verdict: 'send_back' }" in js
    assert "dataset: { verdict: 'disapprove' }" in js


def test_curator_review_view_has_responsive_styles():
    html = INDEX_HTML.read_text()
    start = html.index('id="view-curator-review"')
    end = html.index('id="view-image-studio"', start)
    block = html[start:end]
    assert '@media (max-width: 640px)' in block
    assert '@media (max-width: 480px)' in block
    assert '@media (max-width: 1280px)' in block


def test_curator_review_js_exports_pure_functions():
    run_node(
        """
for (const name of ['escapeHtml', 'formatDuration', 'relTime', 'reviewDecisionLabel', 'reviewDecisionClass', 'commentTypeClass', 'commentTypeLabel', 'severityClass', 'severityLabel', 'parseStructuredDiff', 'createReviewQueueItemElement', 'showVerdictPanel', 'computeDiff', 'renderDiff']) {
    assert.equal(typeof c[name], 'function', name);
}
assert.equal(typeof c.COMPUTE_DIFF_MAX_LINES, 'number');
"""
    )


def test_helpers_do_not_leak_onto_global():
    run_node(
        """
for (const name of ['escapeHtml', 'formatDuration', 'parseStructuredDiff', 'createReviewQueueItemElement']) {
    assert.equal(typeof globalThis[name], 'undefined', name);
}
"""
    )
