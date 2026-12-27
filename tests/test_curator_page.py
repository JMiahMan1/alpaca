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
assert.equal(c.isActive('paused_checking'), true);
assert.equal(c.isActive('starting'), true);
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
assert.deepEqual(q['glm-5.3-flash'], {accepted: 1, with_fixes: 1, rejected: 1, sent_back: 0, unreviewed: 1});
assert.deepEqual(q['iceman'], {accepted: 1, with_fixes: 0, rejected: 0, sent_back: 0, unreviewed: 1});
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


def test_turned_back_badge():
    run_node(
        """
const badge = c.turnedBackBadge({turned_back: 4});
assert.ok(badge.includes('turned back 4 times'), badge);
assert.ok(badge.includes('curator-bad'), badge);
assert.equal(c.turnedBackBadge({turned_back: 0}), '');
assert.equal(c.turnedBackBadge({}), '');
assert.equal(c.turnedBackBadge(null), '');
const recent = c.renderRecentItem({id: 'j1', state: 'awaiting_review', turned_back: 4, worktree: '/wt'});
assert.match(recent, /turned back 4 times/);
const now = c.renderNowItem({id: 'j1', state: 'running', turned_back: 2, worktree: '/wt'});
assert.match(now, /turned back 2 times/);
const none = c.renderRecentItem({id: 'j1', state: 'awaiting_review', turned_back: 0, worktree: '/wt'});
assert.ok(!none.includes('turned back'), none);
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


def test_curator_view_markup_has_phase2_controls():
    html = INDEX_HTML.read_text()
    start = html.index('id="view-curator"')
    end = html.index('id="view-image-studio"', start)
    block = html[start:end]
    for token in ["curator-probe-routes", "curator-review-badge", "curator-show-heartbeats"]:
        assert token in block, token


def test_success_rate():
    run_node(
        """
assert.equal(c.successRate(4, 3), 75);
assert.equal(c.successRate(2, 1), 50);
assert.equal(c.successRate(3, 3), 100);
assert.equal(c.successRate(0, 0), null);
assert.equal(c.successRate(null, null), null);
"""
    )


def test_model_table_rows_add_success_rate_and_fallthroughs():
    run_node(
        """
const track = {models: [
  {model: 'glm', jobs: 4, finished: 3, fallthroughs: 2, points: 1.5, expected_minutes_per_finished_job: 10},
  {model: 'iceman', jobs: 2, finished: 2, fallthroughs: 0, points: 3.0, expected_minutes_per_finished_job: 5},
]};
const jobs = [{model: 'nvidia/glm-free', review: {decision: 'accepted'}}];
const rows = c.modelTableRows(track, jobs);
assert.equal(rows.length, 2);
assert.deepEqual(rows[0], {model: 'iceman', jobs: 2, finished: 2, is_local: false, context_tokens: null, success_rate: 100, fallthroughs: 0,
  expected_minutes_per_finished_job: 5, accepted: 0, with_fixes: 0, rejected: 0, points: 3.0});
assert.deepEqual(rows[1], {model: 'glm', jobs: 4, finished: 3, is_local: false, context_tokens: null, success_rate: 75, fallthroughs: 2,
  expected_minutes_per_finished_job: 10, accepted: 1, with_fixes: 0, rejected: 0, points: 1.5});
"""
    )


def test_model_table_rows_keeps_local_models_with_zero_jobs():
    run_node(
        """
const track = {models: [
  {model: 'inkling-2-mini:nvfp4', jobs: 0, finished: 0, points: 0.0,
   expected_minutes_per_finished_job: null, is_local: true, context_tokens: 131072},
  {model: 'glm', jobs: 4, finished: 3, points: 1.5,
   expected_minutes_per_finished_job: 10, is_local: false, context_tokens: null},
  {model: 'never-used', jobs: 0, finished: 0, points: 5,
   expected_minutes_per_finished_job: null, is_local: false, context_tokens: null},
]};
const jobs = [];
const rows = c.modelTableRows(track, jobs);
assert.equal(rows.length, 2);
assert.deepEqual(rows.map(r => r.model), ['glm', 'inkling-2-mini:nvfp4']);
assert.deepEqual(rows[0], {model: 'glm', jobs: 4, finished: 3, is_local: false, context_tokens: null,
  success_rate: 75, fallthroughs: 0,
  expected_minutes_per_finished_job: 10, accepted: 0, with_fixes: 0, rejected: 0, points: 1.5});
assert.deepEqual(rows[1], {model: 'inkling-2-mini:nvfp4', jobs: 0, finished: 0, is_local: true,
  context_tokens: 131072, success_rate: null, fallthroughs: 0,
  expected_minutes_per_finished_job: null, accepted: 0, with_fixes: 0, rejected: 0, points: 0});
"""
    )


def test_review_badge_levels():
    run_node(
        """
assert.deepEqual(c.reviewBadge(null), {count: 0, age_s: null, level: 'none'});
assert.deepEqual(c.reviewBadge({awaiting_review_count: 0}), {count: 0, age_s: null, level: 'none'});
assert.deepEqual(c.reviewBadge({awaiting_review_count: 2, oldest_unreviewed_age_s: 3600}),
  {count: 2, age_s: 3600, level: 'amber'});
assert.deepEqual(c.reviewBadge({awaiting_review_count: 1, oldest_unreviewed_age_s: 90000}),
  {count: 1, age_s: 90000, level: 'red'});
assert.deepEqual(c.reviewBadge({awaiting_review_count: 3}), {count: 3, age_s: null, level: 'amber'});
"""
    )


def test_provider_rows():
    run_node(
        """
const status = {providers: [
  {provider: 'opencode', label: 'OpenCode', status: 'ok', total_routes: 3, free_routes: 3,
   states: {ok: 3, rate_limited: 0}, earliest_reset_at: null, vision_caveat: null},
  {provider: 'nvidia', label: 'NVIDIA NIM', status: 'degraded', total_routes: 2, free_routes: 2,
   states: {ok: 1, rate_limited: 1}, earliest_reset_at: '2026-12-15T00:00:00',
   vision_caveat: 'attachments unreliable'},
]};
const rows = c.providerRows(status);
assert.equal(rows.length, 2);
assert.equal(rows[0].provider, 'opencode');
assert.equal(rows[0].ok, 3);
assert.equal(rows[0].problems.length, 0);
assert.equal(rows[1].provider, 'nvidia');
assert.equal(rows[1].ok, 1);
assert.equal(rows[1].problems.length, 1);
assert.equal(rows[1].problems[0].state, 'rate_limited');
assert.equal(rows[1].problems[0].count, 1);
assert.equal(rows[1].vision_caveat, 'attachments unreliable');
assert.deepEqual(c.providerRows(null), []);
"""
    )


def test_curate_body():
    run_node(
        """
assert.deepEqual(
  c.curateBody({kind: 'backend_agentic', privacy: 'private', needs_vision: true, small_fix: false, lane: 3}),
  {needs_vision: true, small_fix: false, kind: 'backend_agentic', privacy: 'private', lane: 3});
assert.deepEqual(c.curateBody({}), {needs_vision: false, small_fix: false});
assert.deepEqual(c.curateBody({kind: '', privacy: '', lane: ''}), {needs_vision: false, small_fix: false});
assert.deepEqual(c.curateBody({lane: '4'}), {needs_vision: false, small_fix: false, lane: 4});
"""
    )


def test_events_path():
    run_node(
        """
assert.equal(c.eventsPath('job_1', 5, true), 'jobs/job_1/events?after=5&hide_heartbeats=true');
assert.equal(c.eventsPath('job_1', 5, false), 'jobs/job_1/events?after=5');
assert.equal(c.eventsPath('job_1', null, true), 'jobs/job_1/events?hide_heartbeats=true');
assert.equal(c.eventsPath('job_1', null, false), 'jobs/job_1/events');
assert.equal(c.eventsPath('job/1', null, false), 'jobs/job%2F1/events');
"""
    )


def test_reset_countdown():
    run_node(
        """
const nowMs = Date.UTC(2026, 0, 1, 12, 0, 0);
const nowSec = nowMs / 1000;
assert.equal(c.resetCountdown(nowSec + 600, nowMs), 'resets in 10m');
assert.equal(c.resetCountdown(nowSec - 3600, nowMs), 'reset due');
assert.equal(c.resetCountdown(nowSec + 7200, nowMs), 'resets in 2h');
assert.equal(c.resetCountdown('2026-01-01T12:10:00Z', nowMs), 'resets in 10m');
assert.equal(c.resetCountdown(null, nowMs), '');
assert.equal(c.resetCountdown('', nowMs), '');
assert.equal(c.resetCountdown('not-a-date', nowMs), '');
"""
    )


def test_review_label_mappings():
    run_node(
        """
assert.equal(c.reviewLabel({decision: 'accepted'}), 'Accepted');
assert.equal(c.reviewLabel({decision: 'accepted_with_fixes'}), 'Accepted with fixes');
assert.equal(c.reviewLabel({decision: 'rejected'}), 'Rejected');
assert.equal(c.reviewLabel({decision: 'ai_reviewed_committed'}), 'AI reviewed & committed');
assert.equal(c.reviewLabel({decision: 'committed_and_pushed'}), 'Committed & pushed');
assert.equal(c.reviewLabel({decision: 'ai_issues_found'}), 'AI found issues');
assert.equal(c.reviewLabel(null), 'Not reviewed');
assert.equal(c.reviewLabel({}), 'Not reviewed');
"""
    )


def test_review_pill_class():
    run_node(
        """
assert.equal(c.reviewPillClass('Accepted'), 'curator-ok');
assert.equal(c.reviewPillClass('AI reviewed & committed'), 'curator-ok');
assert.equal(c.reviewPillClass('Committed & pushed'), 'curator-ok');
assert.equal(c.reviewPillClass('Accepted with fixes'), 'curator-throttled');
assert.equal(c.reviewPillClass('AI found issues'), 'curator-throttled');
assert.equal(c.reviewPillClass('Rejected'), 'curator-bad');
assert.equal(c.reviewPillClass('Not reviewed'), 'curator-unknown');
assert.equal(c.reviewPillClass(null), 'curator-unknown');
assert.equal(c.reviewPillClass(undefined), 'curator-unknown');
"""
    )


def test_ai_issues_rendering():
    run_node(
        """
assert.equal(c.renderAiIssues(null), '');
assert.equal(c.renderAiIssues({}), '');
assert.equal(c.renderAiIssues({ai_issues: null}), '');
assert.equal(c.renderAiIssues({ai_issues: []}), '');
const html = c.renderAiIssues({ai_issues: [
  {severity: 'high', file: 'src/a.py', detail: 'fix the typo'},
  {severity: 'low', file: 'src/b.py', detail: 'minor'},
]});
assert.ok(html.includes('AI review issues'));
assert.ok(html.includes('src/a.py: fix the typo'));
assert.ok(html.includes('src/b.py: minor'));
assert.ok(html.includes('curator-throttled'));
const none = c.renderAiIssues({ai_issues: [], review: {decision: 'accepted'}});
assert.equal(none, '');
"""
    )


def test_is_queued_state():
    run_node(
        """
assert.equal(c.isQueuedState('queued'), true);
assert.equal(c.isQueuedState('requested'), true);
assert.equal(c.isQueuedState('running'), false);
assert.equal(c.isQueuedState('cancelling'), false);
assert.equal(c.isQueuedState('done'), false);
assert.equal(c.isQueuedState(null), false);
"""
    )


def test_job_state_label():
    run_node(
        """
assert.equal(c.jobStateLabel('queued'), 'Queued');
assert.equal(c.jobStateLabel('requested'), 'Queued');
assert.equal(c.jobStateLabel('running'), 'running');
assert.equal(c.jobStateLabel('cancelling'), 'cancelling');
assert.equal(c.jobStateLabel('done'), 'done');
assert.equal(c.jobStateLabel(''), 'unknown');
assert.equal(c.jobStateLabel(null), 'unknown');
"""
    )


def test_job_state_class():
    run_node(
        """
assert.equal(c.jobStateClass('queued'), 'curator-queued');
assert.equal(c.jobStateClass('requested'), 'curator-queued');
assert.equal(c.jobStateClass('running'), 'curator-throttled');
assert.equal(c.jobStateClass('cancelling'), 'curator-throttled');
assert.equal(c.jobStateClass('failed'), 'curator-bad');
assert.equal(c.jobStateClass('cancelled'), 'curator-unknown');
assert.equal(c.jobStateClass('done'), 'curator-ok');
assert.equal(c.jobStateClass(null), 'curator-unknown');
"""
    )


def test_now_counts_never_counts_queued_as_running():
    run_node(
        """
const jobs = [
  {id: 'a', state: 'queued'},
  {id: 'b', state: 'requested'},
  {id: 'c', state: 'running'},
  {id: 'd', state: 'cancelling'},
  {id: 'e', state: 'done'},
];
assert.deepEqual(c.nowCounts(jobs), {running: 2, queued: 2});
assert.deepEqual(c.nowCounts([]), {running: 0, queued: 0});
assert.deepEqual(c.nowCounts(null), {running: 0, queued: 0});
assert.deepEqual(c.nowCounts([{state: 'running'}]), {running: 1, queued: 0});
"""
    )


def test_curator_view_has_queued_pill_style():
    html = INDEX_HTML.read_text()
    assert "#view-curator .curator-queued {" in html

def test_provider_of_prefers_declared_provider_then_model_prefix():
    run_node(
        """
assert.equal(c.providerOf({model_provider_id: 'openrouter', model: 'openrouter/free/model'}), 'openrouter');
assert.equal(c.providerOf({model: 'nvidia/some/model'}), 'nvidia');
assert.equal(c.providerOf({model: 'opencode/big-pickle'}), 'opencode');
assert.equal(c.providerOf({model: 'local-model.gguf'}), '');
assert.equal(c.providerOf({model: ''}), '');
assert.equal(c.providerOf(null), '');
"""
    )


def test_provider_badge_renders_pill_and_keeps_full_model_title():
    run_node(
        """
const badge = c.providerBadge({model_provider_id: 'openrouter', model: 'openrouter/free/model'});
assert.match(badge, /curator-provider/);
assert.match(badge, />openrouter</);
assert.match(badge, /title="openrouter\\/free\\/model"/);
assert.equal(c.providerBadge({model: 'local-model.gguf'}), '');
"""
    )


def test_provider_breakdown_counts_running_by_provider_and_queued_separately():
    run_node(
        """
const jobs = [
  {id: 'a', state: 'running', model: 'opencode/big-pickle', model_provider_id: 'opencode'},
  {id: 'b', state: 'queued', model: 'opencode/big-pickle', model_provider_id: 'opencode'},
  {id: 'c', state: 'running', model: 'openrouter/free/model', model_provider_id: 'openrouter'},
  {id: 'd', state: 'starting', model: 'opencode/other', model_provider_id: 'opencode'},
  {id: 'e', state: 'requested', model: 'nvidia/foo', model_provider_id: 'nvidia'},
  {id: 'f', state: 'done', model: 'opencode/old', model_provider_id: 'opencode'},
];
const b = c.providerBreakdown(jobs, {awaiting_review_count: 3});
assert.deepEqual(b.running, [
  {provider: 'opencode', count: 2},
  {provider: 'openrouter', count: 1},
]);
assert.equal(b.runningTotal, 3);
assert.equal(b.queued, 2);
assert.equal(b.awaitingReview, 3);
"""
    )


def test_worktree_name_and_lane_priority_label():
    run_node(
        """
assert.equal(c.worktreeName('/app/data/curator/worktrees/SharedLLM-weather-dedup-fix'), 'SharedLLM-weather-dedup-fix');
assert.equal(c.worktreeName('C:\\\\worktrees\\\\foo\\\\'), 'foo');
assert.equal(c.worktreeName(''), '');
assert.equal(c.worktreeName(null), '');
assert.equal(c.lanePriorityLabel({lane: 1, priority: 2}), 'L1 P2');
assert.equal(c.lanePriorityLabel({lane: 0, priority: 0}), 'L0 P0');
assert.equal(c.lanePriorityLabel({lane: null, priority: 2}), '');
assert.equal(c.lanePriorityLabel(null), '');
"""
    )


def test_elapsed_text_uses_injected_clock():
    run_node(
        """
const now = Date.parse('2026-01-01T00:10:00Z');
assert.equal(c.elapsedText('2026-01-01T00:09:15Z', now), '45s');
assert.equal(c.elapsedText('2026-01-01T00:00:00Z', now), '10m');
assert.equal(c.elapsedText(null, now), 'waiting');
assert.equal(c.elapsedText('not-a-date', now), 'waiting');
"""
    )


def test_render_now_item_shows_provider_model_harness_worktree_elapsed_attempts_commits_wait_reason():
    run_node(
        """
const html = c.renderNowItem({
  id: 'job_1',
  title: 'Fix weather dedup',
  state: 'running',
  model: 'openrouter/free/model-a',
  model_provider_id: 'openrouter',
  harness: 'opencode',
  kind: 'curator_job',
  lane: 2,
  priority: 1,
  worktree: '/app/data/curator/worktrees/SharedLLM-weather-dedup-fix',
  started_at: '2026-01-01T00:00:00Z',
  attempts: 3,
  commits: 2,
  wait_reason: null,
  last_commit: {subject: 'Fix dedup'},
}, {nowMs: Date.parse('2026-01-01T00:12:00Z'), cancelPending: false});
assert.match(html, /curator-provider/);
assert.match(html, />openrouter</);
assert.match(html, /model-a/);
assert.match(html, /harness opencode/);
assert.match(html, /curator_job/);
assert.match(html, /L2 P1/);
assert.match(html, /SharedLLM-weather-dedup-fix/);
assert.match(html, /elapsed/);
assert.match(html, /12m/);
assert.match(html, /attempts 3/);
assert.match(html, /commits 2/);
assert.match(html, /Fix dedup/);
assert.match(html, /curator-now-toggle/);
assert.match(html, /curator-events-job_1/);
assert.doesNotMatch(html, /waiting for capacity/);
"""
    )


def test_every_job_says_when_it_started_how_long_it_runs_and_when_it_ended():
    run_node(
        """
const text = (html) => html.replace(/<[^>]+>/g, ' ').replace(/\\s+/g, ' ').trim();
const at = (job, now, timeZone) => text(c.jobTimesLine(job, {nowMs: Date.parse(now), timeZone}));
const run = {state: 'running', started_at: '2026-01-02T01:14:00Z'};
// Past midnight, and in the viewer's own time zone.
assert.equal(at(run, '2026-01-02T07:26:00Z', 'America/Phoenix'), 'Started Jan 1, 6:14 PM running for 6h 12m');
assert.equal(at(run, '2026-01-02T07:26:00Z', 'UTC'), 'Started Jan 2, 1:14 AM running for 6h 12m');
const done = {...run, state: 'done', ended_at: '2026-01-02T02:03:00Z'};
assert.equal(at(done, '2026-01-02T07:26:00Z', 'UTC'), 'Started Jan 2, 1:14 AM Finished Jan 2, 2:03 AM took 49m');
assert.equal(at({state: 'queued', created_at: '2026-01-02T01:14:00Z'}, '2026-01-02T01:20:00Z', 'UTC'),
    'Added Jan 2, 1:14 AM not started yet');
// Waiting again after it had begun: the time goes on from the first start.
assert.equal(at({...run, state: 'queued'}, '2026-01-02T01:20:00Z', 'UTC'), 'Started Jan 2, 1:14 AM 6m so far');
assert.match(c.jobTimesLine(run, {}), /datetime="2026-01-02T01:14:00Z"/);
// The clock is updated each second by this mark, on running and finished cards alike the line is there.
assert.match(c.renderNowItem({id: 'j', ...run}, {}), /curator-job-times.*data-started-at="2026-01-02T01:14:00Z"/s);
assert.match(c.renderRecentItem({id: 'j', ...done}), /curator-job-times/);
"""
    )


def test_render_now_item_shows_wait_reason_for_queued_job():
    run_node(
        """
const html = c.renderNowItem({
  id: 'job_q',
  title: 'Queued job',
  state: 'queued',
  model: 'opencode/big-pickle',
  model_provider_id: 'opencode',
  worktree: '/x/y/my-worktree',
  started_at: null,
  attempts: 0,
  commits: 0,
  wait_reason: 'worktree busy',
}, {nowMs: Date.parse('2026-01-01T00:00:00Z')});
assert.match(html, />opencode</);
assert.match(html, /my-worktree/);
assert.match(html, /worktree busy/);
assert.match(html, /curator-now-toggle/);
"""
    )


def test_render_recent_item_shows_provider_badge_and_metadata():
    run_node(
        """
const html = c.renderRecentItem({
  id: 'job_r',
  title: 'Recent job',
  state: 'done',
  model: 'nvidia/some/model-x',
  model_provider_id: 'nvidia',
  harness: 'opencode',
  worktree: '/srv/worktrees/repo-fix',
  run_seconds: 90,
  attempts: 2,
  commits: 1,
  fixups: ['one'],
  review: {decision: 'accepted'},
  last_commit: 'done',
});
assert.match(html, /curator-provider/);
assert.match(html, />nvidia</);
assert.match(html, /model-x/);
assert.match(html, /repo-fix/);
assert.match(html, /attempts 2/);
assert.match(html, /commits 1/);
"""
    )


def test_render_now_summary_shows_active_by_provider_breakdown():
    run_node(
        """
const html = c.renderNowSummary([
  {state: 'running', model: 'opencode/a', model_provider_id: 'opencode'},
  {state: 'running', model: 'opencode/b', model_provider_id: 'opencode'},
  {state: 'running', model: 'openrouter/c', model_provider_id: 'openrouter'},
  {state: 'queued', model: 'openrouter/d', model_provider_id: 'openrouter'},
], {awaiting_review_count: 1});
assert.match(html, /curator-now-summary/);
assert.match(html, /opencode: 2/);
assert.match(html, /openrouter: 1/);
assert.match(html, /queued: 1/);
assert.match(html, /awaiting review: 1/);
assert.doesNotMatch(html, /done: 1/);
"""
    )

def test_format_usd():
    run_node(
        """
assert.equal(c.formatUsd(0), '$0.00');
assert.equal(c.formatUsd(0.0), '$0.00');
assert.equal(c.formatUsd(0.0042), '$0.0042');
assert.equal(c.formatUsd(0.14), '$0.14');
assert.equal(c.formatUsd(12.48), '$12.48');
assert.equal(c.formatUsd(null), '--');
assert.equal(c.formatUsd(undefined), '--');
"""
    )


def test_format_tokens():
    run_node(
        """
assert.equal(c.formatTokens(0), '0');
assert.equal(c.formatTokens(999), '999');
assert.equal(c.formatTokens(1200), '1.2k');
assert.equal(c.formatTokens(465000), '465k');
assert.equal(c.formatTokens(2400000), '2.4M');
assert.equal(c.formatTokens(null), '0');
"""
    )


def test_queued_reason_category_labels():
    run_node(
        """
assert.equal(c.queuedReasonCategory('worktree_busy'), 'Worktree Lock');
assert.equal(c.queuedReasonCategory('max_active_limit'), 'Concurrency Limit');
assert.equal(c.queuedReasonCategory('local_gpu_busy'), 'Local GPU Busy');
assert.equal(c.queuedReasonCategory('provider_capacity'), 'Provider Capacity');
assert.equal(c.queuedReasonCategory('queued'), 'Queue Order');
assert.equal(c.queuedReasonCategory('something_else'), 'something else');
"""
    )


def test_header_saved_in_all_uses_overall_summary_not_job_list():
    run_node(
        """
// The header must show the server-provided overall total, not a sum over the
// visible job list. A small list must not shrink the amount.
const jobs = [
  {state: 'done', tokens: {input: 1, output: 1, reasoning: 0, cache_read: 0, cache_write: 0, total: 2}, would_have_cost_usd: 0.001},
];
const overall = {total_tokens: {input: 100, output: 50, reasoning: 0, cache_read: 0, cache_write: 0, total: 150}, total_would_have_cost_usd: 0.5};
const html = c.renderNowSummary(jobs, {}, overall);
assert.match(html, /Saved in all/);
assert.match(html, /~\\$0\\.50/);
assert.match(html, /150 tok/);
assert.doesNotMatch(html, /~\\$0\\.001/);

// When no overall summary is provided, do not invent a total by summing jobs.
const noSummary = c.renderNowSummary(jobs, {}, null);
assert.doesNotMatch(noSummary, /Saved in all/);
assert.doesNotMatch(noSummary, /~\\$0\\.001/);
"""
    )


def test_job_cost_pill_renders_commercial_and_unpriced():
    run_node(
        """
const priced = c.jobCostPill({tokens: {total: 1200}, would_have_cost_usd: 0.0042, would_have_cost_source: 'openrouter/deepseek/deepseek-chat', would_have_cost_rate_kind: 'exact'});
assert.match(priced, /~\\$0\\.0042 commercial/);
assert.match(priced, /1\\.2k tok/);
assert.match(priced, /openrouter\\/deepseek\\/deepseek-chat/);
assert.match(priced, /exact/);

const unpriced = c.jobCostPill({tokens: {total: 465000}, would_have_cost_usd: null, would_have_cost_rate_kind: 'unpriced'});
assert.match(unpriced, /465k tok \\(unpriced\\)/);

const none = c.jobCostPill({tokens: {total: 0}, would_have_cost_usd: null});
assert.equal(none, '');
"""
    )


def test_render_cost_breakdown_shows_tokens_rates_and_attempts():
    run_node(
        """
const html = c.renderCostBreakdown({
  tokens: {input: 1000, output: 500, reasoning: 100, cache_read: 2000, cache_write: 10, total: 3610},
  actual_cost_usd: 0,
  would_have_cost_usd: 0.13,
  would_have_cost_source: 'openrouter/qwen/qwen3-35b-a3b',
  would_have_cost_rate_kind: 'exact',
  attempt_costs: [
    {attempt_number: 1, model: 'openrouter/qwen/qwen3-35b-a3b', provider: 'openrouter', tokens: {total: 3610}, would_have_cost_usd: 0.13, rate_kind: 'exact', rate_source: 'openrouter/qwen/qwen3-35b-a3b', rate_per_1m: {input: 20000, output: 150000, cache_read: 10000, cache_write: 0}}
  ]
});
assert.match(html, /Cost (&amp;|&) Token Breakdown/);
assert.match(html, /Input tokens/);
assert.match(html, /Cache read tokens/);
assert.match(html, /Output tokens/);
assert.match(html, /Reasoning tokens/);
assert.match(html, /Cache write tokens/);
assert.match(html, /Actual cost/);
assert.match(html, /\\$0\\.00/);
assert.match(html, /Would have cost/);
assert.match(html, /~\\$0\\.13/);
assert.match(html, /openrouter\\/qwen\\/qwen3-35b-a3b/);
assert.match(html, /Per-attempt/);
"""
    )


def test_render_now_item_shows_cost_pill_and_clickable_model():
    run_node(
        """
const html = c.renderNowItem({
  id: 'job_cost_1',
  title: 'Cost job',
  state: 'running',
  model: 'openrouter/free/model-a',
  model_provider_id: 'openrouter',
  started_at: '2026-01-01T00:00:00Z',
  attempts: 1,
  commits: 0,
  tokens: {total: 2400},
  would_have_cost_usd: 0.12,
  would_have_cost_source: 'openrouter/free/model-a-paid',
  would_have_cost_rate_kind: 'exact',
}, {nowMs: Date.parse('2026-01-01T00:01:00Z')});
assert.match(html, /~\\$0\\.12 commercial/);
assert.match(html, /2\\.4k tok/);
assert.match(html, /curator-model-link/);
assert.match(html, /data-model-id="openrouter\\/free\\/model-a"/);
"""
    )


def test_render_recent_item_shows_cost_pill_and_clickable_model():
    run_node(
        """
const html = c.renderRecentItem({
  id: 'job_cost_2',
  title: 'Recent cost job',
  state: 'done',
  model: 'nvidia/some/model-x',
  model_provider_id: 'nvidia',
  run_seconds: 90,
  attempts: 2,
  commits: 1,
  tokens: {total: 500},
  would_have_cost_usd: null,
  would_have_cost_rate_kind: 'unpriced',
});
assert.match(html, /500 tok \\(unpriced\\)/);
assert.match(html, /curator-model-link/);
assert.match(html, /data-model-id="nvidia\\/some\\/model-x"/);
"""
    )


def test_render_now_item_queued_reason_button_and_popover_container():
    run_node(
        """
const html = c.renderNowItem({
  id: 'job_q2',
  title: 'Queued job',
  state: 'queued',
  model: 'opencode/big-pickle',
  model_provider_id: 'opencode',
  queued_reason: 'Waiting for worktree lock',
  queued_reason_code: 'worktree_busy',
  queue_position: 2,
  queued_blocking_job_id: 'job_1',
  queued_blocking_title: 'Other job',
  queued_details: {worktree: '/tmp/wt'},
}, {nowMs: Date.parse('2026-01-01T00:00:00Z')});
assert.match(html, /curator-queued-btn/);
assert.match(html, /data-queued-job="job_q2"/);
assert.match(html, /Waiting for worktree lock/);
assert.match(html, /curator-queued-popover/);
assert.match(html, /curator-queued-popover-job_q2/);
"""
    )


def test_render_now_summary_includes_cost_badge_and_interactive_queued_button():
    run_node(
        """
const html = c.renderNowSummary([
  {state: 'running', model: 'opencode/a', model_provider_id: 'opencode', tokens: {total: 1000}, would_have_cost_usd: 0.5},
  {state: 'queued', model: 'openrouter/d', model_provider_id: 'openrouter', queued_reason: 'Provider capacity', queued_reason_code: 'provider_capacity', queue_position: 1},
], {awaiting_review_count: 0}, {total_tokens: {total: 1000}, total_would_have_cost_usd: 0.5});
assert.match(html, /Saved in all ~\\$0\\.50/);
assert.match(html, /1k tok/);
assert.match(html, /curator-queued-summary-btn/);
assert.match(html, /queued: 1/);
"""
    )


def test_pricing_badge_renders_free_and_paid():
    run_node(
        """
const paid = c.pricingBadge({free_providers: [{provider_id: 'opencode'}], paid_providers: [{provider_id: 'openrouter'}], cheapest_paid: {provider_id: 'openrouter', native_id: 'openrouter/m', price_in_usd_per_1m: 0.02, price_out_usd_per_1m: 0.15}});
assert.match(paid, /\\$0\\.02 \\/ \\$0\\.15 per 1M/);
assert.match(paid, /1 free \\/ 1 paid/);
const freeOnly = c.pricingBadge({free_providers: [{provider_id: 'opencode'}], paid_providers: [], cheapest_paid: null});
assert.match(freeOnly, /Free/);
assert.match(freeOnly, /1 free \\/ 0 paid/);
"""
    )


def test_rejection_block_shows_reason_who_and_button():
    run_node(
        """
const html = c.rejectionBlock({
  id: 'job_1', state: 'rejected',
  rejection: {reason: 'The test skips the edge case.', by: 'person', at: '2026-12-23T10:00:00Z',
              follow_up_job_id: null,
              work_kept: {worktree: '/wt/x', branch: 'curator/x', head_sha: 'abcdef1234567890', commits: 2, uncommitted: ['a.py']}},
});
assert.match(html, /The test skips the edge case\\./);
assert.match(html, /by person/);
assert.match(html, /2026-12-23T10:00:00Z/);
assert.match(html, /data-continue-job="job_1"/);
assert.match(html, /Fix it, keep the work/);
assert.match(html, /branch curator\\/x/);
assert.match(html, /head abcdef12/);
assert.match(html, /1 uncommitted file\\(s\\) kept/);
assert.doesNotMatch(html, /continued by job/);
"""
    )


def test_rejection_block_links_the_job_that_carried_on():
    run_node(
        """
const html = c.rejectionBlock({
  id: 'job_1', state: 'rejected',
  rejection: {reason: 'Wrong output format.', by: 'AI reviewer', at: '2026-12-23T11:00:00Z',
              follow_up_job_id: 'job_2', work_kept: null},
});
assert.match(html, /Wrong output format\\./);
assert.match(html, /data-job-link="job_2"/);
assert.match(html, /continued by job job_2/);
assert.match(html, /Fix it, keep the work/);
"""
    )


def test_rejection_block_of_an_old_job_does_not_invent_a_reason():
    run_node(
        """
const html = c.rejectionBlock({id: 'job_1', state: 'rejected', rejection: null});
assert.match(html, /No reason was recorded/);
assert.match(html, /data-continue-job="job_1"/);
const noBlock = c.rejectionBlock({id: 'job_1', state: 'rejected'});
assert.match(noBlock, /No reason was recorded/);
"""
    )


def test_rejection_block_is_empty_for_other_states():
    run_node(
        """
assert.equal(c.rejectionBlock({id: 'j', state: 'done', rejection: {reason: 'x'}}), '');
assert.equal(c.rejectionBlock({id: 'j', state: 'awaiting_review'}), '');
assert.equal(c.rejectionBlock(null), '');
assert.equal(c.rejectionBlock(undefined), '');
"""
    )


def test_render_recent_item_carries_the_rejection_block():
    run_node(
        """
const html = c.renderRecentItem({
  id: 'job_9', state: 'rejected', title: 'Broken thing', model: 'opencode/x',
  rejection: {reason: 'It crashes on empty input.', by: 'person', at: '2026-12-23T12:00:00Z',
              follow_up_job_id: null, work_kept: null},
});
assert.match(html, /It crashes on empty input\\./);
assert.match(html, /data-continue-job="job_9"/);
assert.match(html, /Fix it, keep the work/);
"""
    )


def test_a_provider_with_one_answering_model_counts_as_answering():
    run_node(
        """
const status = { providers: [
  { provider: 'a', free_routes: 3, status: 'degraded', states: { ok: 1, rate_limited: 2 } },
  { provider: 'b', free_routes: 2, status: 'exhausted', states: { quota_exhausted: 2 } },
  { provider: 'paid', free_routes: 0, status: 'ok', states: { ok: 4 } },
] };
assert.deepEqual(c.answeringProviders(status), { answering: 1, free: 2 });
assert.deepEqual(c.answeringProviders(null), { answering: 0, free: 0 });
"""
    )


def test_only_a_job_that_curator_stopped_waits_for_a_person():
    run_node(
        """
const groups = c.reviewGroups([{ job_id: 'a', state: 'awaiting_review' }, { job_id: 'b', state: 'needs_human' }, { job_id: 'c', state: 'failed' }]);
assert.deepEqual(groups.person.map((r) => r.job_id), ['b', 'c']);
assert.deepEqual(groups.curator.map((r) => r.job_id), ['a']);
assert.deepEqual(c.reviewGroups(null), { person: [], curator: [] });
"""
    )
