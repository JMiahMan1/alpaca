import json
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
CURATOR_JS = ROOT / "web/static/js/curator.js"
INDEX_HTML = ROOT / "web/templates/index.html"


def run_node(code):
    node = shutil.which("node")
    if not node:
        pytest.skip("Node.js required for curator frontend tests")
    script = (
        "const assert = require('node:assert/strict');\n"
        f"const c = require({json.dumps(str(CURATOR_JS))});\n"
        + code
        + "\n"
    )
    result = subprocess.run([node, "-e", script], capture_output=True, text=True, timeout=10)
    assert result.returncode == 0, result.stdout + result.stderr


def test_short_model():
    run_node(
        """
assert.equal(c.shortModel('nvidia/z-ai/glm-5.3-flash'), 'glm-5.3-flash');
assert.equal(c.shortModel('opencode/iceman-free'), 'iceman');
assert.equal(c.shortModel('opencode/big-pickle'), 'big-pickle');
assert.equal(c.shortModel(''), '');
assert.equal(c.shortModel(null), '');
"""
    )


def test_format_duration():
    run_node(
        """
assert.equal(c.formatDuration(45), '45s');
assert.equal(c.formatDuration(720), '12m');
assert.equal(c.formatDuration(3900), '1h 05m');
assert.equal(c.formatDuration(0), '0s');
"""
    )


def test_is_active():
    run_node(
        """
assert.equal(c.isActive('requested'), true);
assert.equal(c.isActive('queued'), true);
assert.equal(c.isActive('running'), true);
assert.equal(c.isActive('cancelling'), true);
assert.equal(c.isActive('failed'), false);
assert.equal(c.isActive('cancelled'), false);
assert.equal(c.isActive('awaiting_review'), false);
assert.equal(c.isActive('unknown_state'), false);
assert.equal(c.isActive(null), false);
"""
    )


def test_review_label():
    run_node(
        """
assert.equal(c.reviewLabel(null), 'Not reviewed');
assert.equal(c.reviewLabel(undefined), 'Not reviewed');
assert.equal(c.reviewLabel({}), 'Not reviewed');
assert.equal(c.reviewLabel({decision: 'accepted'}), 'Accepted');
assert.equal(c.reviewLabel({decision: 'accepted_with_fixes'}), 'Accepted with fixes');
assert.equal(c.reviewLabel({decision: 'rejected'}), 'Rejected');
"""
    )


def test_quality_by_model():
    run_node(
        """
const jobs = [
  {model: 'nvidia/z-ai/glm-5.3-flash', review: {decision: 'accepted'}},
  {model: 'nvidia/z-ai/glm-5.3-flash', review: {decision: 'accepted_with_fixes'}},
  {model: 'nvidia/z-ai/glm-5.3-flash', review: {decision: 'rejected'}},
  {model: 'nvidia/z-ai/glm-5.3-flash', review: null},
  {model: 'opencode/iceman-free', review: {decision: 'accepted'}},
  {model: 'opencode/iceman-free'},
];
const q = c.qualityByModel(jobs);
assert.deepEqual(q['glm-5.3-flash'], {accepted: 1, with_fixes: 1, rejected: 1, unreviewed: 1});
assert.deepEqual(q['iceman'], {accepted: 1, with_fixes: 0, rejected: 0, unreviewed: 1});
"""
    )


def test_model_rows_sorted_and_joined():
    run_node(
        """
const track = {
  models: [
    {model: 'glm-5.3-flash', jobs: 4, finished: 3, minutes: 30, expected_minutes_per_finished_job: 10, points: 1.5},
    {model: 'iceman', jobs: 2, finished: 2, minutes: 20, expected_minutes_per_finished_job: 10, points: 3.0},
    {model: 'no-reviews', jobs: 1, finished: 1, minutes: 5, expected_minutes_per_finished_job: 5, points: -0.5},
  ]
};
const jobs = [
  {model: 'nvidia/z-ai/glm-5.3-flash', review: {decision: 'accepted'}},
  {model: 'nvidia/z-ai/glm-5.3-flash', review: {decision: 'rejected'}},
  {model: 'opencode/iceman-free', review: {decision: 'accepted_with_fixes'}},
];
const rows = c.modelRows(track, jobs);
assert.equal(rows.length, 3);
assert.deepEqual(rows.map(r => r.model), ['iceman', 'glm-5.3-flash', 'no-reviews']);
assert.deepEqual(rows[0], {model: 'iceman', jobs: 2, finished: 2, expected_minutes_per_finished_job: 10, accepted: 0, with_fixes: 1, rejected: 0, points: 3.0});
assert.deepEqual(rows[1], {model: 'glm-5.3-flash', jobs: 4, finished: 3, expected_minutes_per_finished_job: 10, accepted: 1, with_fixes: 0, rejected: 1, points: 1.5});
assert.deepEqual(rows[2], {model: 'no-reviews', jobs: 1, finished: 1, expected_minutes_per_finished_job: 5, accepted: 0, with_fixes: 0, rejected: 0, points: -0.5});
"""
    )


def test_model_rows_keep_models_that_finished_or_were_reviewed():
    run_node(
        """
const track = {models: [
  {model: 'iceman', jobs: 3, finished: 3, points: 2},
  {model: 'never-used', jobs: 0, finished: 0, points: 5},
  {model: 'tried-never-finished', jobs: 4, finished: 0, points: -3},
  {model: 'reviewed-only', jobs: 1, finished: 0, points: 0},
]};
const jobs = [{model: 'opencode/reviewed-only-free', review: {decision: 'rejected'}}];
assert.deepEqual(c.modelRows(track, jobs).map(r => r.model), ['iceman', 'reviewed-only']);
"""
    )


def test_helpers_do_not_leak_onto_the_page():
    run_node(
        """
for (const name of ['shortModel', 'formatDuration', 'isActive', 'modelRows', 'splitJobs']) {
  assert.equal(typeof globalThis[name], 'undefined', name);
}
"""
    )


def test_split_jobs():
    run_node(
        """
const jobs = [];
for (let i = 0; i < 30; i++) jobs.push({id: 'done-' + i, state: 'failed'});
jobs.unshift({id: 'r1', state: 'running'});
jobs.unshift({id: 'q1', state: 'queued'});
jobs.push({id: 'c1', state: 'cancelling'});
jobs.push({id: 'req1', state: 'requested'});
const out = c.splitJobs(jobs);
assert.deepEqual(out.now.map(j => j.id), ['q1', 'r1', 'c1', 'req1']);
assert.equal(out.recent.length, 25);
assert.ok(out.recent.every(j => !['requested','queued','running','cancelling'].includes(j.state)));
"""
    )


def test_next_poll_delay():
    run_node(
        """
assert.equal(c.nextPollDelay('curator', true), 10000);
assert.equal(c.nextPollDelay('curator', false), null);
assert.equal(c.nextPollDelay('models', true), null);
assert.equal(c.nextPollDelay('other', false), null);
assert.equal(c.nextPollDelay('', true), null);
"""
    )


def test_curator_view_markup_has_required_ids():
    html = INDEX_HTML.read_text()
    start = html.index('id="view-curator"')
    # Scope check to the curator view block.
    end = html.index('id="view-image-studio"', start)
    block = html[start:end]
    for token in ["curator-root", "curator-reload", "curator-refresh-catalog", "curator-status"]:
        assert token in block, token
