import json
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
CURATOR_JS = ROOT / "web/static/js/curator.js"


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


def test_ratings_format_unknown_never_zero():
    run_node(
        """
assert.equal(c.ratingsFormatValue('unknown', 'accuracy'), 'unknown');
assert.equal(c.ratingsFormatValue(null, 'median_time_to_finish_s'), 'unknown');
assert.equal(c.ratingsFormatValue(undefined, 'tokens_per_second'), 'unknown');
assert.equal(c.ratingsFormatValue('', 'completeness'), 'unknown');
assert.equal(c.ratingsFormatValue(0.9123, 'accuracy'), '91.2%');
assert.equal(c.ratingsFormatValue(120, 'median_time_to_finish_s'), '2m');
assert.equal(c.ratingsFormatValue(12.34, 'tokens_per_second'), '12.3 tok/s');
assert.equal(c.ratingsFormatValue(3, 'findings_confirmed'), '3');
"""
    )


def test_sort_ratings_models_by_tap_columns():
    run_node(
        """
const models = [
  {model: 'slow-but-accurate', accuracy: 0.95, median_time_to_finish_s: 300, jobs_worked: 4, tokens_per_second: 5, completeness: 1, findings_confirmed: 0, all_round_score: 80},
  {model: 'fast', accuracy: 0.5, median_time_to_finish_s: 30, jobs_worked: 8, tokens_per_second: 50, completeness: 0.5, findings_confirmed: 2, all_round_score: 60},
  {model: 'unknown-speed', accuracy: 0.8, median_time_to_finish_s: 'unknown', jobs_worked: 5, tokens_per_second: 'unknown', completeness: 'unknown', findings_confirmed: 1, all_round_score: 'unknown'},
];
const byAccuracy = c.sortRatingsModels(models, 'accuracy', false);
assert.deepEqual(byAccuracy.map(m => m.model), ['slow-but-accurate', 'unknown-speed', 'fast']);
const bySpeed = c.sortRatingsModels(models, 'median_time_to_finish_s', true);
assert.deepEqual(bySpeed.map(m => m.model), ['fast', 'slow-but-accurate', 'unknown-speed']);
const byName = c.sortRatingsModels(models, 'model', true);
assert.deepEqual(byName.map(m => m.model), ['fast', 'slow-but-accurate', 'unknown-speed']);
"""
    )


def test_winner_summary_uses_metric_and_job_count():
    run_node(
        """
const winners = {
  writer: {model: 'alpha', jobs: 5, accuracy: 0.9},
  reviewer: {model: 'beta', jobs: 4, findings_confirmed: 7},
  fastest: {model: 'gamma', jobs: 6, median_time_to_finish_s: 42},
  allround: {model: 'delta', jobs: 9, all_round_score: 88.5},
};
assert.deepEqual(c.ratingsWinnerSummary('writer', winners.writer), {kind:'writer', title:'Best writer', model:'alpha', value:'90.0%', jobs:5, metricLabel:'Accuracy'});
assert.deepEqual(c.ratingsWinnerSummary('reviewer', winners.reviewer), {kind:'reviewer', title:'Best reviewer', model:'beta', value:'7', jobs:4, metricLabel:'Confirmed findings'});
assert.deepEqual(c.ratingsWinnerSummary('fastest', winners.fastest), {kind:'fastest', title:'Fastest', model:'gamma', value:'42s', jobs:6, metricLabel:'Median finish time'});
assert.deepEqual(c.ratingsWinnerSummary('allround', winners.allround), {kind:'allround', title:'All round', model:'delta', value:'88.5', jobs:9, metricLabel:'All-round score'});
assert.equal(c.ratingsWinnerSummary('writer', null), null);
assert.equal(c.ratingsWinnerSummary('writer', {}), null);
"""
    )


def test_not_rated_and_empty_state_inputs_are_safe():
    run_node(
        """
const models = [
  {model: 'new-model', accuracy: 'unknown', median_time_to_finish_s: 'unknown', jobs_worked: 1, tokens_per_second: 'unknown', completeness: 'unknown', findings_confirmed: 0, all_round_score: 'unknown'},
];
const sorted = c.sortRatingsModels(models, 'accuracy', false);
assert.equal(sorted.length, 1);
assert.equal(sorted[0].model, 'new-model');
assert.equal(c.ratingsFormatValue(sorted[0].accuracy, 'accuracy'), 'unknown');
assert.equal(c.ratingsFormatValue(sorted[0].median_time_to_finish_s, 'median_time_to_finish_s'), 'unknown');
assert.deepEqual(c.sortRatingsModels([], 'accuracy', false), []);
"""
    )


def test_failed_answer_shape_has_no_winners():
    run_node(
        """
const data = {period:'30', count:0, min_jobs_to_win:3, models:[], winners:{writer:null, reviewer:null, fastest:null, allround:null}};
assert.deepEqual(c.sortRatingsModels(data.models, 'accuracy', false), []);
for (const kind of ['writer','reviewer','fastest','allround']) {
  assert.equal(c.ratingsWinnerSummary(kind, data.winners[kind]), null);
}
"""
    )


def test_unknown_jobs_and_threshold_never_become_zero():
    run_node(
        """
const summary = c.ratingsWinnerSummary('writer', {model: 'alpha', jobs: 'unknown', accuracy: 0.9});
assert.equal(summary.jobs, 'unknown');
assert.equal(c.ratingsJobsText(summary.jobs), 'unknown jobs');
assert.equal(c.ratingsMinJobsValue('unknown'), 'unknown');
assert.equal(c.ratingsMinJobsValue(undefined), 'unknown');
assert.equal(c.ratingsMinJobsValue(''), 'unknown');
assert.equal(c.ratingsMinJobsValue(3), 3);
assert.equal(c.ratingsIsRated('unknown', 'unknown'), false);
assert.equal(c.ratingsIsRated(1, 'unknown'), true);
assert.equal(c.ratingsIsRated(2, 3), false);
const html = c.renderRatingsPanelHtml({
  period:'30', count:1, min_jobs_to_win:'unknown',
  models:[{model:'m1', tokens_per_second:'unknown', median_time_to_finish_s:'unknown', finished_jobs:1, jobs:1, jobs_worked:1, accuracy:'unknown', completeness:'unknown', findings_confirmed:0, all_round_score:'unknown'}],
  winners:{writer:{model:'m1', jobs:'unknown', accuracy:'unknown'}, reviewer:null, fastest:null, allround:null}
}, {period:'30', sortColumn:'accuracy', sortAsc:false});
assert.match(html, /unknown jobs/);
assert.doesNotMatch(html, /\b0 jobs\b/);
assert.match(html, /enough finished jobs/);
assert.doesNotMatch(html, /at least 3 finished jobs/);
"""
    )


def test_empty_panel_shows_empty_state_text():
    run_node(
        """
const html = c.renderRatingsPanelHtml({
  period:'30', count:0, min_jobs_to_win:3, models:[],
  winners:{writer:null, reviewer:null, fastest:null, allround:null}
}, {period:'30', sortColumn:'accuracy', sortAsc:false});
assert.match(html, /No model ratings yet/);
assert.match(html, /Ratings appear after jobs finish/);
"""
    )


def test_failed_answer_renders_retry_control():
    run_node(
        """
const html = c.renderRatingsError('The ratings service could not be reached.');
assert.match(html, /The ratings could not be loaded/);
assert.match(html, /The ratings service could not be reached/);
assert.match(html, /data-ratings-retry/);
assert.match(html, /Try again/);
"""
    )


def test_not_rated_model_appears_in_mobile_card_list():
    run_node(
        """
const html = c.renderRatingsPanelHtml({
  period:'30', count:2, min_jobs_to_win:3,
  models:[
    {model:'openrouter/rated-model', tokens_per_second:24.5, median_time_to_finish_s:95, finished_jobs:6, jobs:6, jobs_worked:6, accuracy:0.92, completeness:1.0, findings_confirmed:0, all_round_score:84.2},
    {model:'openrouter/new-model', tokens_per_second:'unknown', median_time_to_finish_s:'unknown', finished_jobs:1, jobs:1, jobs_worked:1, accuracy:'unknown', completeness:'unknown', findings_confirmed:0, all_round_score:'unknown'}
  ],
  winners:{writer:null, reviewer:null, fastest:null, allround:null}
}, {period:'30', sortColumn:'accuracy', sortAsc:false, showUnrated:true});
assert.match(html, /curator-ratings-cards/);
assert.ok(html.includes('openrouter/new-model'));
assert.match(html, /Not rated yet/);
assert.match(html, /data-ratings-sort-select/);
assert.match(html, /data-ratings-sort-dir/);
"""
    )
