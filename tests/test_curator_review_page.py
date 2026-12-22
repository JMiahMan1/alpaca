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
    script = (
        "const assert = require('node:assert/strict');\n"
        f"const c = require({json.dumps(str(CURATOR_REVIEW_JS))});\n"
        + code
        + "\n"
    )
    result = subprocess.run([node, "-e", script], capture_output=True, text=True, timeout=10)
    assert result.returncode == 0, result.stdout + result.stderr


def test_escape_html():
    run_node(
        """
assert.equal(c.escapeHtml(''), '');
assert.equal(c.escapeHtml('<script>'), '&lt;script&gt;');
assert.equal(c.escapeHtml('"test"'), '&quot;test&quot;');
assert.equal(c.escapeHtml("'test'"), '&#39;test&#39;');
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
assert.equal(c.commentTypeClass('human'), 'curator-comment-human');
assert.equal(c.commentTypeClass('ai'), 'curator-comment-ai');
assert.equal(c.commentTypeClass('system'), 'curator-comment-system');
assert.equal(c.commentTypeClass('unknown'), 'curator-comment-unknown');
"""
    )


def test_comment_type_label():
    run_node(
        """
assert.equal(c.commentTypeLabel('human'), 'Human');
assert.equal(c.commentTypeLabel('ai'), 'AI finding');
assert.equal(c.commentTypeLabel('system'), 'System');
assert.equal(c.commentTypeLabel('unknown'), 'Unknown');
"""
    )


def test_parse_diff_simple():
    run_node(
        """
const diff = `diff --git a/src/foo.py b/src/foo.py
--- a/src/foo.py
+++ b/src/foo.py
@@ -1,3 +1,4 @@
 def hello():
-    print("world")
+    print("world!")
+    print("new line")
     return 0
`;
const files = c.parseDiff(diff);
assert.equal(files.length, 1);
assert.equal(files[0].oldPath, 'src/foo.py');
assert.equal(files[0].newPath, 'src/foo.py');
assert.equal(files[0].hunks.length, 1);
const hunk = files[0].hunks[0];
assert.equal(hunk.oldStart, 1);
assert.equal(hunk.oldLines, 3);
assert.equal(hunk.newStart, 1);
assert.equal(hunk.newLines, 4);
assert.equal(hunk.lines.length, 6);
assert.equal(hunk.lines[0].type, 'context');
assert.equal(hunk.lines[1].type, 'remove');
assert.equal(hunk.lines[2].type, 'add');
assert.equal(hunk.lines[3].type, 'add');
assert.equal(hunk.lines[4].type, 'context');
assert.equal(hunk.lines[5].type, 'context');
assert.equal(hunk.lines[5].content, '');
"""
    )


def test_parse_diff_multiple_files():
    run_node(
        """
const diff = `diff --git a/src/a.py b/src/a.py
--- a/src/a.py
+++ b/src/a.py
@@ -1 +1 @@
-old
+new
diff --git a/src/b.py b/src/b.py
--- a/src/b.py
+++ b/src/b.py
@@ -1 +1 @@
-foo
+bar
`;
const files = c.parseDiff(diff);
assert.equal(files.length, 2);
assert.equal(files[0].oldPath, 'src/a.py');
assert.equal(files[1].oldPath, 'src/b.py');
"""
    )


def test_parse_diff_empty():
    run_node(
        """
assert.deepEqual(c.parseDiff(''), []);
assert.deepEqual(c.parseDiff(null), []);
"""
    )


def test_render_comment():
    run_node(
        """
const comment = {
    id: 'c1',
    type: 'human',
    author: 'Alice',
    body: 'This looks good',
    created_at: new Date(Date.now() - 60000).toISOString(),
};
const html = c.renderComment(comment);
assert.ok(html.includes('curator-comment-human'));
assert.ok(html.includes('Human'));
assert.ok(html.includes('Alice'));
assert.ok(html.includes('m ago'));
assert.ok(html.includes('This looks good'));
"""
    )


def test_render_comment_ai():
    run_node(
        """
const comment = {
    id: 'c2',
    type: 'ai',
    author: 'AI Reviewer',
    body: 'Found a bug',
    created_at: new Date().toISOString(),
};
const html = c.renderComment(comment);
assert.ok(html.includes('curator-comment-ai'));
assert.ok(html.includes('AI finding'));
"""
    )


def test_build_review_queue_item():
    run_node(
        """
const job = {
    id: 'job_123',
    title: 'Fix the bug',
    model: 'openrouter/model',
    updated_at: new Date(Date.now() - 3600000).toISOString(),
};
const html = c.buildReviewQueueItem(job);
assert.ok(html.includes('data-review-job="job_123"'));
assert.ok(html.includes('Fix the bug'));
assert.ok(html.includes('h ago'));
assert.ok(html.includes('openrouter/model'));
"""
    )


def test_build_review_queue_item_no_model():
    run_node(
        """
const job = { id: 'job_1', title: 'Test' };
const html = c.buildReviewQueueItem(job);
assert.ok(html.includes('data-review-job="job_1"'));
assert.ok(html.includes('Test'));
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
    # The subtabs are rendered dynamically by JavaScript, check for the container
    assert 'id="curator-review-tabs"' in block


def test_curator_review_js_renders_subtabs():
    js = CURATOR_REVIEW_JS.read_text()
    assert 'data-tab="${t.id}"' in js
    # Check the tab items array has the three tabs
    assert "'changes'" in js
    assert "'commits'" in js
    assert "'conversation'" in js


def test_curator_review_view_has_verdict_bar():
    html = INDEX_HTML.read_text()
    start = html.index('id="view-curator-review"')
    end = html.index('id="view-image-studio"', start)
    block = html[start:end]
    # The verdict bar is rendered dynamically by JavaScript, check for the container
    assert 'id="curator-review-verdict-bar"' in block


def test_curator_review_js_renders_verdict_buttons():
    js = CURATOR_REVIEW_JS.read_text()
    assert 'data-verdict="approve"' in js
    assert 'data-verdict="change_myself"' in js
    assert 'data-verdict="send_back"' in js
    assert 'data-verdict="disapprove"' in js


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
for (const name of ['escapeHtml', 'formatDuration', 'relTime', 'reviewDecisionLabel', 'reviewDecisionClass', 'commentTypeClass', 'commentTypeLabel', 'parseDiff', 'renderFileDiff', 'renderComment', 'renderChangesTab', 'renderCommitsTab', 'renderConversationTab', 'buildReviewQueueItem']) {
    assert.equal(typeof c[name], 'function', name);
}
"""
    )


def test_helpers_do_not_leak_onto_global():
    run_node(
        """
for (const name of ['escapeHtml', 'formatDuration', 'parseDiff', 'buildReviewQueueItem']) {
    assert.equal(typeof globalThis[name], 'undefined', name);
}
"""
    )