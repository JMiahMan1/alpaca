// Curator tab: live view of jobs, models and code quality. The dashboard relays
// /api/curator/* to the alpaca-curator service. Everything lives in one closure
// so none of these names leak onto window; the pure helpers are exported for
// the node tests only.
(function () {

function shortModel(nativeId) {
    const raw = String(nativeId == null ? '' : nativeId);
    const last = raw.split('/').pop() || '';
    return last.replace(/(:free|-free)$/i, '').toLowerCase();
}

function formatDuration(seconds) {
    const total = Math.max(0, Math.floor(Number(seconds) || 0));
    if (total < 60) return `${total}s`;
    const minutes = Math.floor(total / 60);
    if (minutes < 60) return `${minutes}m`;
    const hours = Math.floor(minutes / 60);
    const rem = minutes % 60;
    return `${hours}h ${String(rem).padStart(2, '0')}m`;
}

function formatUsd(value) {
    if (value === null || value === undefined || value === '') return '--';
    const num = Number(value);
    if (!Number.isFinite(num)) return '--';
    if (num === 0) return '$0.00';
    const abs = Math.abs(num);
    const sign = num < 0 ? '-' : '';
    if (abs < 0.01) {
        const fixed = abs.toFixed(4);
        return `${sign}$${fixed.replace(/0+$/, '').replace(/\.$/, '.00')}`;
    }
    if (abs < 10) return `${sign}$${abs.toFixed(2)}`;
    return `${sign}$${abs.toFixed(2)}`;
}

function formatTokens(count) {
    if (count === null || count === undefined || count === '') return '0';
    const num = Number(count);
    if (!Number.isFinite(num) || num <= 0) return '0';
    if (num < 1000) return String(Math.round(num));
    if (num < 1000000) {
        const k = num / 1000;
        const label = k >= 100 ? String(Math.round(k)) : k.toFixed(1).replace(/\.0$/, '');
        return `${label}k`;
    }
    const m = num / 1000000;
    const label = m >= 100 ? String(Math.round(m)) : m.toFixed(1).replace(/\.0$/, '');
    if (m < 1000) return `${label}M`;
    return `${(num / 1000000000).toFixed(2)}B`;
}

function queuedReasonCategory(code) {
    const value = String(code == null ? '' : code);
    if (value === 'worktree_busy') return 'Worktree Lock';
    if (value === 'max_active_limit') return 'Concurrency Limit';
    if (value === 'local_gpu_busy') return 'Local GPU Busy';
    if (value === 'provider_capacity') return 'Provider Capacity';
    if (value === 'queued') return 'Queue Order';
    return value ? value.replace(/_/g, ' ') : 'Queued';
}

function isActive(state) {
    return ['requested', 'queued', 'running', 'cancelling', 'paused_checking', 'starting'].includes(state);
}

// A job submitted to the scheduler but not executing yet. 'requested' is the
// legacy state name for the same thing; both render as Queued.
function isQueuedState(state) {
    return ['queued', 'requested'].includes(state);
}

// Human label for a job state pill. Queued jobs say "Queued" so a waiting job
// is never mistaken for a running one.
function jobStateLabel(state) {
    if (isQueuedState(state)) return 'Queued';
    return String(state == null || state === '' ? 'unknown' : state);
}

// Job-pill badge class: teal for queued, amber for active, red for failed,
// gray for cancelled/unknown, green for finished.
function jobStateClass(state) {
    if (isQueuedState(state)) return 'curator-queued';
    if (isActive(state)) return 'curator-throttled';
    if (state === 'failed') return 'curator-bad';
    if (!state || state === 'unknown' || state === 'cancelled') return 'curator-unknown';
    return 'curator-ok';
}

// A stopped job that will go on by itself says when, and which try it is,
// so an automatic continue never reads like a request for a person. Shown
// only while asks_person is false; a job that truly waits for a person
// never gets this badge.
function continuesBadge(job) {
    if (!job || job.asks_person || !job.continues_at) return '';
    const when = new Date(job.continues_at);
    if (Number.isNaN(when.getTime())) return '';
    const time = when.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
    const tryNo = (Number(job.recovery_try) || 0) + 1;
    return `<span class="curator-pill curator-queued" title="this job goes on by itself">Goes on at ${escapeHtml(time)} (try ${tryNo})</span>`;
}

// A worktree whose same work keeps coming back from review. The count spans
// every job of the worktree since the last accepted review (three-strikes
// rule), so repeat offenders are visible at a glance.
function turnedBackBadge(job) {
    const count = Number(job && job.turned_back) || 0;
    if (count <= 0) return '';
    return `<span class="curator-pill curator-bad" title="same work sent back this many times since the last accepted review">turned back ${count} times</span>`;
}

// Where approved work is on its way into the main branch (curator/landing.py).
function landingBadge(job) {
    const landing = job && job.landing;
    if (!landing || !landing.state || landing.state === 'not here') return '';
    const words = {
        waiting: ['Waiting to merge', 'curator-queued'],
        checks: ['Merging: checks run', 'curator-queued'],
        merged: ['Merged', 'curator-ok'],
        'sent back': ['Did not merge, sent back', 'curator-bad'],
        'reviewed again': ['Reviewed again before merging', 'curator-queued'],
        'needs a person': ['Merge needs you', 'curator-bad'],
    }[landing.state];
    if (!words) return '';
    return `<span class="curator-pill ${words[1]}" title="${escapeHtml(landing.detail || '')}">${words[0]}</span>`;
}

// Splits the Now card's jobs into running vs queued so the header count never
// counts a queued job as running.
function nowCounts(jobs) {
    const counts = { running: 0, queued: 0 };
    (jobs || []).forEach((job) => {
        const state = job && job.state;
        if (isQueuedState(state)) counts.queued += 1;
        else if (['running', 'cancelling', 'paused_checking', 'starting'].includes(state)) counts.running += 1;
    });
    return counts;
}

function reviewLabel(review) {
    const decision = review && review.decision;
    if (decision === 'accepted') return 'Accepted';
    if (decision === 'accepted_with_fixes') return 'Accepted with fixes';
    if (decision === 'rejected') return 'Rejected';
    if (decision === 'ai_reviewed_committed') return 'AI reviewed & committed';
    if (decision === 'committed_and_pushed') return 'Committed & pushed';
    if (decision === 'ai_issues_found') return 'AI found issues';
    if (decision === 'sent_back') return 'Sent back';
    return 'Not reviewed';
}

function qualityByModel(jobs) {
    const out = {};
    (jobs || []).forEach((job) => {
        const key = shortModel(job && job.model);
        if (!out[key]) out[key] = { accepted: 0, with_fixes: 0, rejected: 0, sent_back: 0, unreviewed: 0 };
        const decision = job && job.review && job.review.decision;
        if (decision === 'accepted') out[key].accepted += 1;
        else if (decision === 'accepted_with_fixes') out[key].with_fixes += 1;
        else if (decision === 'rejected') out[key].rejected += 1;
        else if (decision === 'sent_back') out[key].sent_back += 1;
        else out[key].unreviewed += 1;
    });
    return out;
}

function modelRows(trackRecord, jobs) {
    const quality = qualityByModel(jobs || []);
    const models = (trackRecord && trackRecord.models) || [];
    return models.filter((row) => {
        const q = quality[String(row.model || '').toLowerCase()];
        return (Number(row.finished) || 0) > 0 || (q && (q.accepted + q.with_fixes + q.rejected) > 0);
    }).map((row) => {
        const key = String(row.model || '').toLowerCase();
        const q = quality[key] || { accepted: 0, with_fixes: 0, rejected: 0, unreviewed: 0 };
        const points = Number(row.points);
        return {
            model: row.model || '',
            jobs: Number(row.jobs) || 0,
            finished: Number(row.finished) || 0,
            expected_minutes_per_finished_job: row.expected_minutes_per_finished_job == null ? null : Number(row.expected_minutes_per_finished_job),
            accepted: q.accepted,
            with_fixes: q.with_fixes,
            rejected: q.rejected,
            points: Number.isFinite(points) ? points : 0,
        };
    }).sort((a, b) => (b.points - a.points) || a.model.localeCompare(b.model));
}

function successRate(jobs, finished) {
    const total = Number(jobs) || 0;
    if (total <= 0) return null;
    return Math.round(((Number(finished) || 0) / total) * 100);
}

// The Models table rows: the modelRows shape plus the success rate and the
// provider fall-through count. modelRows itself is unchanged so its tests hold.
function modelTableRows(trackRecord, jobs) {
    const quality = qualityByModel(jobs || []);
    const models = (trackRecord && trackRecord.models) || [];
    return models.filter((row) => {
        const q = quality[String(row.model || '').toLowerCase()];
        return Boolean(row.is_local)
            || (Number(row.finished) || 0) > 0
            || (q && (q.accepted + q.with_fixes + q.rejected) > 0);
    }).map((row) => {
        const key = String(row.model || '').toLowerCase();
        const q = quality[key] || { accepted: 0, with_fixes: 0, rejected: 0, unreviewed: 0 };
        const points = Number(row.points);
        const jobCount = Number(row.jobs) || 0;
        const finishedCount = Number(row.finished) || 0;
        return {
            model: row.model || '',
            jobs: jobCount,
            finished: finishedCount,
            is_local: Boolean(row.is_local),
            context_tokens: row.context_tokens ?? null,
            success_rate: successRate(jobCount, finishedCount),
            fallthroughs: Number(row.fallthroughs) || 0,
            expected_minutes_per_finished_job: row.expected_minutes_per_finished_job == null ? null : Number(row.expected_minutes_per_finished_job),
            accepted: q.accepted,
            with_fixes: q.with_fixes,
            rejected: q.rejected,
            points: Number.isFinite(points) ? points : 0,
        };
    }).sort((a, b) => (b.points - a.points) || a.model.localeCompare(b.model));
}

// The header review badge: how many jobs await review and how urgent the
// oldest is. Amber once any job waits, red once the oldest passes 24 hours.
function reviewBadge(health) {
    const count = Number(health && health.awaiting_review_count) || 0;
    const rawAge = health && health.oldest_unreviewed_age_s;
    const age = rawAge == null ? null : Number(rawAge);
    const ageS = Number.isFinite(age) ? age : null;
    let level = 'none';
    if (count > 0) level = (ageS != null && ageS > 86400) ? 'red' : 'amber';
    return { count, age_s: ageS, level };
}

// Curator reviews its finished jobs itself; only a job it stopped with a reason needs a person.
function reviewGroups(reviews) {
    const own = (review) => review.state === 'awaiting_review';
    return { person: (reviews || []).filter((r) => !own(r)), curator: (reviews || []).filter(own) };
}

// How many free providers can take a job now. One model that answers is enough,
// also when others of the same provider are used up.
function answeringProviders(providerStatus) {
    const rows = providerRows(providerStatus).filter((row) => row.free > 0);
    return { answering: rows.filter((row) => row.ok > 0).length, free: rows.length };
}

// The provider health rows: one per provider with its status, route counts,
// problem badges, and vision caveat. Problem states surface as badges.
function providerRows(providerStatus) {
    const providers = (providerStatus && providerStatus.providers) || [];
    const problemStates = ['quota_exhausted', 'rate_limited', 'unavailable', 'capacity_limited',
        'safety_blocked', 'transport_error', 'paid_only'];
    return providers.map((provider) => {
        const states = (provider && provider.states) || {};
        const problems = [];
        problemStates.forEach((state) => {
            const count = Number(states[state]) || 0;
            if (count > 0) problems.push({ state, count });
        });
        return {
            provider: provider.provider || '',
            label: provider.label || provider.provider || '',
            status: provider.status || 'unknown',
            total: Number(provider.total_routes) || 0,
            free: Number(provider.free_routes) || 0,
            ok: Number(states.ok) || 0,
            problems,
            earliest_reset: provider.earliest_reset_at || null,
            vision_caveat: provider.vision_caveat || null,
        };
    });
}

// The body of a POST /api/curate from the routing preview form. lane is a
// scheduling concept the preview echoes, so it rides along when set.
function curateBody(form) {
    const f = form || {};
    const body = {
        needs_vision: !!f.needs_vision,
        small_fix: !!f.small_fix,
    };
    if (f.kind) body.kind = String(f.kind);
    if (f.privacy) body.privacy = String(f.privacy);
    if (f.lane != null && f.lane !== '') {
        const lane = Number(f.lane);
        if (Number.isFinite(lane)) body.lane = Math.round(lane);
    }
    return body;
}

// The events path for a job, with the incremental cursor and the heartbeat
// filter. after is omitted when there is no cursor yet (a full read).
function eventsPath(jobId, after, hideHeartbeats) {
    const params = [];
    if (after != null && after !== '') params.push(`after=${encodeURIComponent(after)}`);
    if (hideHeartbeats) params.push('hide_heartbeats=true');
    const query = params.length ? `?${params.join('&')}` : '';
    return `jobs/${encodeURIComponent(jobId)}/events${query}`;
}

// A reset countdown from an ISO timestamp or an epoch-seconds number. nowMs is
// injectable so the tests can freeze the clock.
function resetCountdown(value, nowMs) {
    if (value == null || value === '') return '';
    let epoch;
    if (typeof value === 'number') {
        epoch = value;
    } else {
        const parsed = new Date(value).getTime();
        if (Number.isNaN(parsed)) return '';
        epoch = parsed / 1000;
    }
    if (!Number.isFinite(epoch) || epoch <= 0) return '';
    const now = nowMs == null ? Date.now() : nowMs;
    const mins = Math.round((epoch * 1000 - now) / 60000);
    if (mins <= 0) return 'reset due';
    if (mins < 60) return `resets in ${mins}m`;
    return `resets in ${Math.round(mins / 60)}h`;
}

function splitJobs(jobs) {
    const all = jobs || [];
    const now = [];
    const recent = [];
    all.forEach((job) => {
        if (isActive(job && job.state)) now.push(job);
        else recent.push(job);
    });
    return { now, recent: recent.slice(0, 25) };
}

function nextPollDelay(activeTab, visible) {
    return activeTab === 'curator' && visible ? 10000 : null;
}

function escapeHtml(value) {
    return String(value == null ? '' : value)
        .replace(/&/g, '&amp;')
        .replace(/</g, '&lt;')
        .replace(/>/g, '&gt;')
        .replace(/"/g, '&quot;')
        .replace(/'/g, '&#39;');
}

// Review-pill badge class: green for accepted/AI-reviewed/committed, amber
// for accepted-with-fixes / AI-found-issues, red for rejected.
function reviewPillClass(review) {
    if (review === 'Accepted' || review === 'AI reviewed & committed' || review === 'Committed & pushed')
        return 'curator-ok';
    if (review === 'Accepted with fixes' || review === 'AI found issues') return 'curator-throttled';
    if (review === 'Rejected') return 'curator-bad';
    return 'curator-unknown';
}

// AI review issues block, rendered for any job that carries ai_issues.
function renderAiIssues(job) {
    const aiIssues = Array.isArray(job && job.ai_issues) ? job.ai_issues : [];
    if (!aiIssues.length) return '';
    const aiIssueList = aiIssues.map((issue) => `<li><span class="curator-pill curator-throttled">${escapeHtml(String(issue.severity))}</span> ${escapeHtml(String(issue.file || ''))}: ${escapeHtml(String(issue.detail || ''))}</li>`).join('');
    return `<div class="curator-detail-block"><div class="curator-detail-label">AI review issues</div><ul class="curator-fixup-list">${aiIssueList}</ul></div>`;
}

function renderCostBreakdown(job) {
    if (!job) return '';
    const tokens = job.tokens || {};
    const total = Number(tokens.total) || 0;
    const would = job.would_have_cost_usd;
    const hasCost = would !== null && would !== undefined;
    const attempts = Array.isArray(job.attempt_costs) ? job.attempt_costs : [];
    if (!hasCost && total <= 0 && !attempts.length) return '';
    const rows = [
        ['Input tokens', formatTokens(tokens.input)],
        ['Cache read tokens', formatTokens(tokens.cache_read)],
        ['Output tokens', formatTokens(tokens.output)],
        ['Reasoning tokens', formatTokens(tokens.reasoning)],
        ['Cache write tokens', formatTokens(tokens.cache_write)],
        ['Total tokens', formatTokens(total)],
        ['Actual cost', '$0.00'],
        ['Would have cost', hasCost ? `~${formatUsd(would)}` : '--'],
        ['Rate source', job.would_have_cost_source || '--'],
        ['Rate kind', job.would_have_cost_rate_kind || '--'],
    ];
    const rate = (attempts.find((a) => a && a.rate_per_1m) || {}).rate_per_1m || null;
    if (rate) {
        const inRate = rate.input != null ? formatUsd(Number(rate.input) / 1000000) : '--';
        const outRate = rate.output != null ? formatUsd(Number(rate.output) / 1000000) : '--';
        const cacheReadRate = rate.cache_read != null ? formatUsd(Number(rate.cache_read) / 1000000) : '--';
        const cacheWriteRate = rate.cache_write != null ? formatUsd(Number(rate.cache_write) / 1000000) : '--';
        rows.push(['Rate ($/1M in/out/cache-read/cache-write)', `${inRate} / ${outRate} / ${cacheReadRate} / ${cacheWriteRate}`]);
    }
    const rowHtml = rows.map((r) => `<tr><th>${escapeHtml(r[0])}</th><td>${escapeHtml(String(r[1]))}</td></tr>`).join('');
    let attemptsHtml = '';
    if (attempts.length) {
        const attemptRows = attempts.map((a) => {
            const t = (a && a.tokens) || {};
            const aTotal = Number(t.total) || 0;
            const aWould = a && a.would_have_cost_usd;
            const provider = a && a.provider ? String(a.provider) : '';
            const model = a && a.model ? String(a.model) : '';
            const label = [model, provider].filter(Boolean).join(' / ') || `Attempt ${a && a.attempt_number != null ? a.attempt_number : '?'}`;
            return `<tr>
                <td>${escapeHtml(label)}</td>
                <td>${escapeHtml(formatTokens(aTotal))}</td>
                <td>${aWould != null ? escapeHtml('~' + formatUsd(aWould)) : '--'}</td>
                <td>${escapeHtml(String((a && a.rate_kind) || '--'))}</td>
                <td>${escapeHtml(String((a && a.rate_source) || '--'))}</td>
            </tr>`;
        }).join('');
        attemptsHtml = `<div class="curator-detail-label" style="margin-top:0.4rem">Per-attempt</div>
            <div class="curator-table-wrap"><table class="curator-table">
            <thead><tr><th>Attempt</th><th>Tokens</th><th>Would have cost</th><th>Rate kind</th><th>Source</th></tr></thead>
            <tbody>${attemptRows}</tbody></table></div>`;
    }
    return `<div class="curator-detail-block"><div class="curator-detail-label">Cost & Token Breakdown</div>
        <div class="curator-table-wrap"><table class="curator-table curator-cost-table"><tbody>${rowHtml}</tbody></table></div>
        ${attemptsHtml}</div>`;
}

// The provider of a job: the route's provider id when the API knows it,
// otherwise the prefix of the model id (everything before the first '/').
// Never a hardcoded provider list, so a brand-new provider shows up with no
// code change. Empty when neither source names one (a bare local model id).
function providerOf(job) {
    if (!job) return '';
    const declared = job.model_provider_id != null && String(job.model_provider_id) !== ''
        ? job.model_provider_id
        : job.provider;
    if (declared != null && String(declared) !== '') return String(declared);
    const model = String(job.model == null ? '' : job.model);
    const slash = model.indexOf('/');
    if (slash <= 0) return '';
    return model.slice(0, slash);
}

// A provider badge rendered beside the model name. The full model id rides in
// the title tooltip, so the badge never hides what actually ran.
function providerBadge(job) {
    const provider = providerOf(job);
    if (!provider) return '';
    const model = job && job.model != null ? String(job.model) : '';
    return `<span class="curator-pill curator-provider" title="${escapeHtml(model)}">${escapeHtml(provider)}</span>`;
}

// The at-a-glance breakdown for the Now header: running count per provider,
// the queued count, and the awaiting-review count from the health payload.
// Queued jobs are never counted as running.
function providerBreakdown(jobs, health) {
    const counts = {};
    let runningTotal = 0;
    let queued = 0;
    (jobs || []).forEach((job) => {
        const state = job && job.state;
        if (isQueuedState(state)) {
            queued += 1;
            return;
        }
        if (!['running', 'cancelling', 'paused_checking', 'starting'].includes(state)) return;
        runningTotal += 1;
        const provider = providerOf(job) || 'unknown';
        counts[provider] = (counts[provider] || 0) + 1;
    });
    const running = Object.keys(counts)
        .map((provider) => ({ provider, count: counts[provider] }))
        .sort((a, b) => (b.count - a.count) || a.provider.localeCompare(b.provider));
    return { running, runningTotal, queued, awaitingReview: reviewBadge(health).count };
}

// The worktree basename: the operator sees SharedLLM-weather-dedup-fix, never
// a full server path. Handles both slash styles and trailing separators.
function worktreeName(path) {
    const text = String(path == null ? '' : path);
    if (!text) return '';
    const parts = text.split(/[/\\]+/).filter((part) => part !== '');
    return parts.length ? parts[parts.length - 1] : '';
}

// The lane/priority label, e.g. "L1 P1", or '' when either value is missing.
function lanePriorityLabel(job) {
    if (!job) return '';
    const lane = job.lane;
    const priority = job.priority;
    if (lane == null || lane === '' || priority == null || priority === '') return '';
    return `L${lane} P${priority}`;
}

// The subject of a job's last commit, from the string or object shapes the
// API may return.
function commitSubject(job) {
    const value = job && job.last_commit;
    if (value == null) return '';
    if (typeof value === 'string') return value;
    return String(value.subject || value.message || value.id || '');
}

// Elapsed wall time since a job started. nowMs is injectable so the tests can
// freeze the clock; a job without a start time is still waiting.
function elapsedText(startedAt, nowMs) {
    if (!startedAt) return 'waiting';
    const then = new Date(startedAt).getTime();
    if (Number.isNaN(then)) return 'waiting';
    const now = nowMs == null ? Date.now() : nowMs;
    return formatDuration(Math.max(0, Math.floor((now - then) / 1000)));
}

// "Dec 26, 6:14 PM" in the viewer's own time zone; the year only when it is
// not the present one. timeZone is injectable so the tests can fix the place.
function dayAndTime(iso, nowMs, timeZone) {
    const when = new Date(iso || '');
    if (!iso || Number.isNaN(when.getTime())) return '';
    const now = new Date(nowMs == null ? Date.now() : nowMs);
    const options = { month: 'short', day: 'numeric', hour: 'numeric', minute: '2-digit' };
    if (timeZone) options.timeZone = timeZone;
    if (when.getFullYear() !== now.getFullYear()) options.year = 'numeric';
    return when.toLocaleString('en-US', options).replace(/\u202f/g, ' ');
}

function timeTag(word, iso, nowMs, timeZone) {
    const text = dayAndTime(iso, nowMs, timeZone);
    if (!text) return '';
    return `<span>${word} <time datetime="${escapeHtml(iso)}" title="${escapeHtml(new Date(iso).toLocaleString())}">${escapeHtml(text)}</time></span>`;
}

// When a job started, how long it has been going and when it ended. The start
// is the job's first attempt: a change of model does not begin it again.
function jobTimesLine(job, options) {
    const opts = options || {};
    const nowMs = opts.nowMs == null ? Date.now() : opts.nowMs;
    const started = job.started_at || '';
    const parts = [];
    if (!started) {
        parts.push(timeTag('Added', job.created_at, nowMs, opts.timeZone));
        if (!job.ended_at) parts.push('<span>not started yet</span>');
    } else {
        parts.push(timeTag('Started', started, nowMs, opts.timeZone));
        if (!job.ended_at) {
            const word = isQueuedState(job.state) ? 'so far' : 'running for';
            const clock = `<strong class="curator-elapsed" data-started-at="${escapeHtml(started)}">${escapeHtml(elapsedText(started, nowMs))}</strong>`;
            parts.push(`<span>${word === 'so far' ? `${clock} so far` : `${word} ${clock}`}</span>`);
        }
    }
    if (job.ended_at) {
        parts.push(timeTag('Finished', job.ended_at, nowMs, opts.timeZone));
        if (started) {
            const took = (new Date(job.ended_at).getTime() - new Date(started).getTime()) / 1000;
            if (Number.isFinite(took)) parts.push(`<span>took <strong>${escapeHtml(formatDuration(took))}</strong></span>`);
        }
    }
    const line = parts.filter(Boolean).join('');
    return line ? `<div class="curator-job-times">${line}</div>` : '';
}

// One Now card item: the full operational picture (provider, model, harness,
// kind, lane/priority, worktree basename, state, elapsed, attempts, commits,
// wait reason, last commit) with the cancel action beside it and a hidden
// events box that the same toggle machinery as Recent jobs fills on demand,
// so a running job is inspectable while it runs.
function renderNowItem(job, options) {
    const opts = options || {};
    const nowMs = opts.nowMs == null ? Date.now() : opts.nowMs;
    const id = escapeHtml(job.id || '');
    const title = escapeHtml((job.title || '').trim() || job.id || '');
    const fullModel = job.model != null ? String(job.model) : '';
    const model = escapeHtml(shortModel(job.model) || fullModel);
    const attempts = Number(job.attempts) || 0;
    const commits = Number(job.commits) || 0;
    const subject = escapeHtml(commitSubject(job));
    const pending = !!opts.cancelPending;
    const cancelLabel = pending ? 'Confirm cancel' : 'Cancel';
    const cancelClass = pending ? 'curator-cancel-confirm' : '';
    const worktree = worktreeName(job.worktree);
    const lanePriority = lanePriorityLabel(job);
    const costPill = jobCostPill(job);
    const wait = isQueuedState(job.state) && job.wait_reason ? escapeHtml(String(job.wait_reason)) : '';
    const queueReason = isQueuedState(job.state) ? job.queued_reason : '';
    const queueCode = isQueuedState(job.state) ? (job.queued_reason_code || 'queued') : '';
    const queuedPill = isQueuedState(job.state) && queueReason
        ? `<button type="button" class="curator-pill curator-queued curator-queued-btn" data-queued-job="${id}" aria-expanded="false" title="${escapeHtml(String(queueReason))}">${escapeHtml(jobStateLabel(job.state))}</button>`
        : `<span class="curator-pill ${jobStateClass(job.state)}">${escapeHtml(jobStateLabel(job.state))}</span>`;
    const modelLabel = model || fullModel || '';
    const meta = [
        providerBadge(job),
        `<button type="button" class="curator-model curator-model-link" data-model-id="${escapeHtml(fullModel)}" title="${escapeHtml(fullModel)}">${escapeHtml(modelLabel)}</button>`,
        costPill,
        job.harness ? `<span class="curator-muted">harness ${escapeHtml(String(job.harness))}</span>` : '',
        job.kind ? `<span class="curator-muted">${escapeHtml(String(job.kind))}</span>` : '',
        lanePriority ? `<span class="curator-muted">${escapeHtml(lanePriority)}</span>` : '',
        worktree ? `<span class="curator-muted curator-worktree" title="${escapeHtml(String(job.worktree || ''))}">${escapeHtml(worktree)}</span>` : '',
        queuedPill,
        turnedBackBadge(job),
        landingBadge(job),
        `<span class="curator-muted">attempts ${attempts}</span>`,
        commits > 0 ? `<span class="curator-pill curator-ok">commits ${commits}</span>` : '',
        continuesBadge(job),
        (wait && !queueReason) ? `<span class="curator-pill curator-queued" title="waiting to start">${wait}</span>` : '',
    ].filter(Boolean).join(' ');
    const queuedPopover = (isQueuedState(job.state) && queueReason)
        ? `<div class="curator-queued-popover d-none" id="curator-queued-popover-${id}" data-queued-popover="${id}"></div>`
        : '';
    return `<div class="curator-now-item" data-job="${id}">
        <div role="button" tabindex="0" class="curator-now-main curator-now-toggle" data-job="${id}" title="${escapeHtml(fullModel)}">
            <div class="curator-now-head">
                ${queuedPill}
                <span class="curator-now-title">${title}</span>
                ${commits > 0 ? `<span class="curator-pill curator-ok">commits ${commits}</span>` : ''}
            </div>
            ${jobTimesLine(job, { nowMs })}
            <div class="curator-now-meta">${[
                providerBadge(job),
                `<button type="button" class="curator-model curator-model-link" data-model-id="${escapeHtml(fullModel)}" title="${escapeHtml(fullModel)}">${escapeHtml(modelLabel)}</button>`,
                job.harness ? `<span class="curator-muted">harness ${escapeHtml(String(job.harness))}</span>` : '',
                job.kind ? `<span class="curator-muted">${escapeHtml(String(job.kind))}</span>` : '',
                lanePriority ? `<span class="curator-muted">${escapeHtml(lanePriority)}</span>` : '',
                worktree ? `<span class="curator-muted curator-worktree" title="${escapeHtml(String(job.worktree || ''))}">${escapeHtml(worktree)}</span>` : '',
                turnedBackBadge(job),
                landingBadge(job),
                `<span class="curator-muted">attempts ${attempts}</span>`,
                costPill,
                (wait && !queueReason) ? `<span class="curator-pill curator-queued" title="waiting to start">${wait}</span>` : '',
            ].filter(Boolean).join('<span class="curator-dot">·</span>')}</div>
            ${subject ? `<div class="curator-muted curator-now-commit">last commit: ${subject}</div>` : ''}
        </div>
        <div class="curator-now-actions">
            <button type="button" class="btn btn-secondary curator-cancel-btn ${cancelClass}" data-cancel-job="${id}">${cancelLabel}</button>
        </div>
    </div>
    ${queuedPopover}
    <div class="curator-events d-none" id="curator-events-${id}"></div>`;
}

// The rejection block of a rejected job's card: the reason in plain words with
// its first lines visible without a click, who rejected it and when, what work
// was kept, a link to the job that carried on, and the one-action
// "Fix it, keep the work" button. Jobs rejected before reasons were required
// show "No reason was recorded"; a reason is never invented here.
function rejectionBlock(job) {
    if (!job || (job.state !== 'rejected' && job.state !== 'cancelled')) return '';
    const id = escapeHtml(job.id || '');
    const rejection = job.rejection || {};
    const reason = String(rejection.reason || 'No reason was recorded');
    const by = rejection.by == null ? '' : String(rejection.by);
    const at = rejection.at == null ? '' : String(rejection.at);
    const follow = rejection.follow_up_job_id == null ? '' : String(rejection.follow_up_job_id);
    const workKept = rejection.work_kept || {};
    const keptBits = [];
    if (workKept.branch) keptBits.push(`branch ${workKept.branch}`);
    if (workKept.head_sha) keptBits.push(`head ${String(workKept.head_sha).slice(0, 8)}`);
    const uncommitted = Array.isArray(workKept.uncommitted) ? workKept.uncommitted : [];
    if (uncommitted.length) keptBits.push(`${uncommitted.length} uncommitted file(s) kept`);
    const kept = keptBits.length
        ? `<span class="curator-muted">work kept: ${escapeHtml(keptBits.join(', '))}</span>`
        : '';
    const meta = [
        by ? `<span class="curator-muted">by ${escapeHtml(by)}</span>` : '',
        at ? `<span class="curator-muted" title="${escapeHtml(at)}">${escapeHtml(at)}</span>` : '',
    ].filter(Boolean).join('<span class="curator-dot">·</span>');
    const followLink = follow
        ? `<span class="curator-muted curator-job-link" role="link" tabindex="0" data-job-link="${escapeHtml(follow)}">continued by job ${escapeHtml(follow)}</span>`
        : '';
    const button = `<button type="button" class="btn btn-secondary curator-continue-btn" data-continue-job="${id}">Fix it, keep the work</button>`;
    return `<div class="curator-rejection">
            <div class="curator-rejection-reason" title="${escapeHtml(reason)}">${escapeHtml(reason)}</div>
            ${meta || kept || followLink ? `<div class="curator-job-line2">${[meta, kept, followLink].filter(Boolean).join('<span class="curator-dot">·</span>')}</div>` : ''}
            <div class="curator-now-actions">${button}</div>
        </div>`;
}

// One Recent jobs row: state pill, title, provider badge beside the model,
// harness, worktree basename, duration, attempts, commits, fix-ups and review
// pills, the rejection block when the job was rejected, plus the hidden events
// box the toggle fills.
function renderRecentItem(job) {
    const id = escapeHtml(job.id || '');
    const title = escapeHtml((job.title || '').trim() || job.id || '');
    const fullModel = job.model != null ? String(job.model) : '';
    const model = escapeHtml(shortModel(job.model) || fullModel);
    const attempts = Number(job.attempts) || 0;
    const commits = Number(job.commits) || 0;
    const worktree = worktreeName(job.worktree);
    const fixups = Array.isArray(job.fixups) ? job.fixups : [];
    const fixupPill = fixups.length > 0 ? `<span class="curator-pill curator-fixup">Fix-ups ${fixups.length}</span>` : '';
    const review = reviewLabel(job.review);
    const needsReview = job.state === 'awaiting_review' && !job.review;
    const reviewPill = needsReview ? '<span class="curator-pill curator-throttled">Needs review</span>' : '';
    const costPill = jobCostPill(job);
    const reviewBadge = (review && review !== 'Unreviewed') ? `<span class="curator-pill ${reviewPillClass(review)}">${escapeHtml(review)}</span>` : '';
    const recentMeta = [
        providerBadge(job),
        `<button type="button" class="curator-model curator-model-link" data-model-id="${escapeHtml(fullModel)}" title="${escapeHtml(fullModel)}">${model}</button>`,
        job.harness ? `<span class="curator-muted">harness ${escapeHtml(String(job.harness))}</span>` : '',
        worktree ? `<span class="curator-muted curator-worktree" title="${escapeHtml(String(job.worktree || ''))}">${escapeHtml(worktree)}</span>` : '',
        `<span class="curator-muted">attempts ${attempts}</span>`,
        costPill,
        turnedBackBadge(job),
        landingBadge(job),
        continuesBadge(job),
    ].filter(Boolean).join('<span class="curator-dot">·</span>');
    return `<div role="button" tabindex="0" class="curator-job" data-job="${id}" title="${escapeHtml(fullModel)}">
            <div class="curator-job-line1">
                <span class="curator-pill ${jobStateClass(job.state)}">${escapeHtml(jobStateLabel(job.state))}</span>
                <span class="curator-job-title">${title}</span>
                <span class="curator-job-badges">${commits > 0 ? `<span class="curator-pill curator-ok">commits ${commits}</span>` : ''}${turnedBackBadge(job)}${fixupPill}${reviewPill}${reviewBadge}</span>
            </div>
            ${jobTimesLine(job)}
            <div class="curator-job-line2">${recentMeta}</div>
            ${rejectionBlock(job)}
        </div>
        <div class="curator-events d-none" id="curator-events-${id}"></div>`;
}

// The Now header strip: running count per provider, the queued count, and the
// awaiting-review count. Empty when nothing is active, so the strip vanishes.
function renderNowSummary(jobs, health, summaryCost) {
    const breakdown = providerBreakdown(jobs, health);
    const cost = summaryCost || null;
    const totalTokens = (cost && cost.total_tokens) || {};
    const totalTok = Number(totalTokens.total) || 0;
    const totalWould = cost && cost.total_would_have_cost_usd;
    const showCost = totalTok > 0 || (totalWould !== null && totalWould !== undefined && Number(totalWould) > 0);
    if (!breakdown.runningTotal && !breakdown.queued && !breakdown.awaitingReview && !showCost) return '';
    const pills = [];
    if (showCost) {
        const wouldValue = Number(totalWould) || 0;
        const tooltip = 'Estimated commercial value of tokens used on free/local models since recording began. Actual spend: $0.00.';
        pills.push(`<span class="curator-pill curator-cost curator-cost-saved" title="${escapeHtml(tooltip)}">Saved in all ~${escapeHtml(formatUsd(wouldValue))} (${escapeHtml(formatTokens(totalTok))} tok)</span>`);
    }
    breakdown.running.forEach((row) => {
        pills.push(`<span class="curator-pill curator-throttled" title="running now">${escapeHtml(row.provider)}: ${row.count}</span>`);
    });
    if (breakdown.queued > 0) {
        pills.push(`<button type="button" class="curator-pill curator-queued curator-queued-btn curator-queued-summary-btn" data-queued-summary="1" aria-expanded="false" title="Queued jobs - click for reasons">queued: ${breakdown.queued}</button>`);
    }
    if (breakdown.awaitingReview > 0) {
        pills.push(`<span class="curator-pill curator-fixup" title="finished jobs awaiting human review">awaiting review: ${breakdown.awaitingReview}</span>`);
    }
    let html = `<div class="curator-now-summary">${pills.join(' ')}</div>`;
    if (breakdown.queued > 0) {
        const queuedJobs = (jobs || []).filter((job) => isQueuedState(job && job.state));
        html += `<div class="curator-queued-popover d-none" id="curator-queued-summary-popover" aria-label="Queued jobs"></div>`;
        // stash data for runtime rendering via data attribute is not safe for complex objects;
        // the runtime will render the popover content from lastPayload.
        void queuedJobs;
    }
    return html;
}



function jobCostPill(job) {
    if (!job) return '';
    const tokens = job.tokens || {};
    const total = Number(tokens.total) || 0;
    const would = job.would_have_cost_usd;
    const rateKind = job.would_have_cost_rate_kind;
    if (would !== null && would !== undefined) {
        const source = job.would_have_cost_source || 'unknown source';
        const kind = rateKind === 'base' ? 'lowest price for the same model in the cloud' : rateKind || 'unknown';
        const title = `Would-have commercial cost (actual $0.00). Source: ${source}. Rate: ${kind}.`;
        return `<span class="curator-pill curator-cost" title="${escapeHtml(title)}">~${escapeHtml(formatUsd(would))} commercial / ${escapeHtml(formatTokens(total))} tok</span>`;
    }
    if (total > 0 && rateKind === 'unpriced') {
        return `<span class="curator-pill curator-cost curator-cost-unpriced" title="Token usage observed, but no commercial rate is available">${escapeHtml(formatTokens(total))} tok (unpriced)</span>`;
    }
    if (total > 0) {
        return `<span class="curator-pill curator-cost curator-cost-unpriced" title="Token usage observed">${escapeHtml(formatTokens(total))} tok</span>`;
    }
    return '';
}

function pricingBadge(pricing) {
    if (!pricing) return '<span class="curator-muted">--</span>';
    const freeCount = Array.isArray(pricing.free_providers) ? pricing.free_providers.length : 0;
    const paid = pricing.cheapest_paid;
    const paidCount = Array.isArray(pricing.paid_providers) ? pricing.paid_providers.length : 0;
    const inRate = (paid && paid.price_in_usd_per_1m !== null && paid.price_in_usd_per_1m !== undefined) ? formatUsd(paid.price_in_usd_per_1m) : null;
    const outRate = (paid && paid.price_out_usd_per_1m !== null && paid.price_out_usd_per_1m !== undefined) ? formatUsd(paid.price_out_usd_per_1m) : null;
    const rate = (inRate && outRate) ? `${inRate} / ${outRate} per 1M` : 'Free';
    const counts = `${freeCount} free / ${paidCount} paid`;
    const title = paid
        ? `Cheapest paid: ${paid.provider_id || ''}/${paid.native_id || ''} (in/out per 1M tokens). ${counts}`
        : `No commercial rate observed. ${counts}`;
    return `<span class="curator-pill ${paid ? 'curator-throttled' : 'curator-ok'}" title="${escapeHtml(title)}">${escapeHtml(rate)}</span> <span class="curator-muted">${escapeHtml(counts)}</span>`;
}

function canonicalModelKey(name) {
    const raw = String(name == null ? '' : name).trim().toLowerCase();
    if (!raw) return '';
    let s = raw.replace(/^~+/, '');
    // if it looks like provider/vendor/model, drop first segment
    const parts = s.split('/').filter(Boolean);
    if (parts.length > 2) s = parts.slice(-2).join('/');
    else if (parts.length === 2) s = parts.slice(1).join('/');
    else s = parts[0] || s;
    s = s.replace(/:free$/i, '').replace(/-free$/i, '');
    s = s.replace(/[^a-z0-9.]+/g, '-').replace(/^-+|-+$/g, '');
    return s;
}

function pricingForModel(pricingSummary, modelName) {
    const models = pricingSummary && Array.isArray(pricingSummary.models) ? pricingSummary.models : [];
    if (!models.length || !modelName) return null;
    const needle = canonicalModelKey(modelName);
    if (!needle) return null;
    for (const item of models) {
        if (!item) continue;
        if (canonicalModelKey(item.canonical_key) === needle) return item;
        const pools = [].concat(item.free_providers || [], item.paid_providers || []);
        for (const p of pools) {
            const nativeId = p && (p.native_id || p.route_id);
            if (nativeId && canonicalModelKey(nativeId) === needle) return item;
            if (nativeId && String(nativeId).toLowerCase().includes(String(modelName).toLowerCase())) return item;
        }
    }
    // loose fallback: canonical key containment
    for (const item of models) {
        const key = canonicalModelKey(item && item.canonical_key);
        if (key && (key === needle || key.includes(needle) || needle.includes(key))) return item;
    }
    return null;
}

function ratingsMetricText(kind) {
    return {
        writer: 'Accuracy',
        reviewer: 'Confirmed findings',
        fastest: 'Median finish time',
        allround: 'All-round score',
    }[kind] || kind;
}

function ratingsWinnerTitle(kind) {
    return {
        writer: 'Best writer',
        reviewer: 'Best reviewer',
        fastest: 'Fastest',
        allround: 'All round',
    }[kind] || kind;
}

function ratingsMetricKey(kind) {
    return {
        writer: 'accuracy',
        reviewer: 'findings_confirmed',
        fastest: 'median_time_to_finish_s',
        allround: 'all_round_score',
    }[kind] || '';
}

function ratingsFormatValue(value, kind) {
    if (value === 'unknown' || value === null || value === undefined || value === '') return 'unknown';
    const num = Number(value);
    if (!Number.isFinite(num)) return 'unknown';
    if (kind === 'accuracy' || kind === 'completeness') return `${(num * 100).toFixed(1)}%`;
    if (kind === 'median_time_to_finish_s') return formatDuration(num);
    if (kind === 'tokens_per_second') return `${num.toFixed(1)} tok/s`;
    if (kind === 'all_round_score') return num.toFixed(1);
    if (kind === 'findings_confirmed' || kind === 'jobs' || kind === 'jobs_worked') return String(Math.round(num));
    if (kind === 'finished_jobs') return Number.isInteger(num) ? String(num) : num.toFixed(1);
    return String(num);
}

function ratingsSortValue(model, column) {
    const value = model ? model[column] : undefined;
    if (value === 'unknown' || value === null || value === undefined || value === '') {
        return column === 'model' ? '' : Number.NEGATIVE_INFINITY;
    }
    if (column === 'model') return String(value).toLowerCase();
    const num = Number(value);
    return Number.isFinite(num) ? num : Number.NEGATIVE_INFINITY;
}

function sortRatingsModels(models, column, asc) {
    const dir = asc ? 1 : -1;
    return (models || []).slice().sort((a, b) => {
        const av = ratingsSortValue(a, column);
        const bv = ratingsSortValue(b, column);
        const aUnknown = column !== 'model' && av === Number.NEGATIVE_INFINITY;
        const bUnknown = column !== 'model' && bv === Number.NEGATIVE_INFINITY;
        if (aUnknown && bUnknown) {
            const nameA = String((a && a.model) || '').toLowerCase();
            const nameB = String((b && b.model) || '').toLowerCase();
            return nameA.localeCompare(nameB);
        }
        if (aUnknown) return 1;
        if (bUnknown) return -1;
        if (av < bv) return -1 * dir;
        if (av > bv) return 1 * dir;
        const nameA = String((a && a.model) || '').toLowerCase();
        const nameB = String((b && b.model) || '').toLowerCase();
        return nameA.localeCompare(nameB);
    });
}

function ratingsWinnerSummary(kind, winner) {
    if (!winner || !winner.model) return null;
    const metric = ratingsMetricKey(kind);
    const jobsRaw = winner.jobs;
    const jobsNum = Number(jobsRaw);
    const jobs = (jobsRaw === 'unknown' || jobsRaw === null || jobsRaw === undefined || jobsRaw === '' || !Number.isFinite(jobsNum))
        ? 'unknown'
        : Math.round(jobsNum);
    return {
        kind,
        title: ratingsWinnerTitle(kind),
        model: winner.model,
        value: ratingsFormatValue(winner[metric], metric),
        jobs: jobs,
        metricLabel: ratingsMetricText(kind),
    };
}

function ratingsMinJobsValue(value) {
    if (value === 'unknown' || value === null || value === undefined || value === '') return 'unknown';
    const num = Number(value);
    return Number.isFinite(num) ? Math.round(num) : 'unknown';
}

function ratingsIsRated(jobsWorked, minJobs) {
    const jobsNum = Number(jobsWorked);
    if (!Number.isFinite(jobsNum)) return false;
    if (minJobs === 'unknown') return jobsNum > 0;
    return jobsNum >= minJobs;
}

function ratingsJobsText(jobs) {
    if (jobs === 'unknown') return 'unknown jobs';
    const n = Number(jobs);
    if (!Number.isFinite(n)) return 'unknown jobs';
    return n + ' job' + (n === 1 ? '' : 's');
}

function ratingsSortLabel(column) {
    return {
        model: 'Model',
        tokens_per_second: 'Speed',
        median_time_to_finish_s: 'Time to finish',
        jobs_worked: 'Jobs finished',
        accuracy: 'Accuracy',
        completeness: 'Completeness',
        findings_confirmed: 'Confirmed findings',
    }[column] || column;
}

function ratingsPeriodLabel(value) {
    if (value === '7') return '7 days';
    if (value === '30') return '30 days';
    return 'All time';
}

function ratingsPeriodValue(value) {
    const raw = String(value || '30').trim().toLowerCase();
    if (raw === '7' || raw === '7d') return '7';
    if (raw === 'all') return 'all';
    return '30';
}

function renderRatingsLoading() {
    return `<div class="curator-card">
                <div class="curator-card-title">Model ratings</div>
                <div style="display:flex; align-items:center; justify-content:center; min-height:120px; color:#64748b;">
                    <svg class="animate-spin -ml-1 mr-3 h-8 w-8 text-sky-400" xmlns="http://www.w3.org/2000/svg" fill="none" viewBox="0 0 24 24">
                        <circle class="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" stroke-width="4"></circle>
                        <path class="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4zm2 5.291A7.962 7.962 0 014 12H0c0 3.042 1.135 5.824 3 7.938l3-2.647z"></path>
                    </svg>
                    <span>Loading ratings...</span>
                </div>
            </div>`;
}

function renderRatingsError(message) {
    return `<div class="curator-card">
                <div class="curator-card-title">Model ratings</div>
                <div class="curator-error">The ratings could not be loaded: ${escapeHtml(message)}</div>
                <div style="margin-top:0.75rem"><button type="button" class="btn btn-primary" data-ratings-retry>Try again</button></div>
            </div>`;
}

function renderRatingsPanelHtml(data, state) {
    const models = Array.isArray(data && data.models) ? data.models : [];
    const winners = (data && data.winners) || {};
    const minJobs = ratingsMinJobsValue(data ? data.min_jobs_to_win : undefined);
    const period = ratingsPeriodValue((data && data.period) || (state && state.period) || '30');
    const sortColumn = (state && state.sortColumn) || 'accuracy';
    const sortAsc = !!(state && state.sortAsc);

    const periods = ['7', '30', 'all'];
    const periodButtons = periods.map((p) => {
        const active = period === p;
        return `<button type="button" class="curator-subtab ${active ? 'active' : ''}" aria-pressed="${active}" data-ratings-period="${p}">${ratingsPeriodLabel(p)}</button>`;
    }).join('');

    const winnerKinds = ['writer', 'reviewer', 'fastest', 'allround'];
    const winnerCards = winnerKinds.map((kind) => {
        const summary = ratingsWinnerSummary(kind, winners[kind]);
        if (!summary) {
            return `<div class="curator-kpi curator-ratings-winner">
                        <span class="curator-kpi-label">${escapeHtml(ratingsWinnerTitle(kind))}</span>
                        <span class="curator-kpi-value curator-ratings-winner-name">No winner yet</span>
                        <span class="curator-kpi-sub">Not enough rated jobs</span>
                    </div>`;
        }
        return `<div class="curator-kpi curator-ratings-winner">
                    <span class="curator-kpi-label">${escapeHtml(summary.title)}</span>
                    <span class="curator-kpi-value curator-ratings-winner-name" title="${escapeHtml(summary.model)}">${escapeHtml(summary.model)}</span>
                    <span class="curator-kpi-sub"><strong>${escapeHtml(summary.value)}</strong> ${escapeHtml(summary.metricLabel.toLowerCase())} | ${escapeHtml(ratingsJobsText(summary.jobs))}</span>
                </div>`;
    }).join('');

    const sorted = sortRatingsModels(models, sortColumn, sortAsc);
    const columns = [
        { key: 'model', label: 'Model' },
        { key: 'tokens_per_second', label: 'Speed' },
        { key: 'median_time_to_finish_s', label: 'Time to finish' },
        { key: 'jobs_worked', label: 'Jobs finished' },
        { key: 'accuracy', label: 'Accuracy' },
        { key: 'completeness', label: 'Completeness' },
        { key: 'findings_confirmed', label: 'Confirmed findings' },
        { key: 'no_work', label: 'Hands in no work' },
    ];
    const heading = (col) => {
        const active = sortColumn === col.key;
        const stateName = active ? (sortAsc ? 'ascending' : 'descending') : 'none';
        const arrow = active ? (sortAsc ? ' (asc)' : ' (desc)') : '';
        return `<th aria-sort="${stateName}"><button type="button" class="curator-sort-btn" data-ratings-sort="${col.key}">${col.label}${arrow}</button></th>`;
    };
    const sortOptions = columns.map((col) => `<option value="${col.key}"${sortColumn === col.key ? ' selected' : ''}>${col.label}</option>`).join('');
    const sortDirLabel = sortAsc ? 'Ascending' : 'Descending';
    const sortBar = `
                    <div class="curator-ratings-sortbar" aria-label="Sort models">
                        <label class="curator-ratings-sortlabel">Sort by
                            <select class="curator-ratings-sortselect" data-ratings-sort-select>${sortOptions}</select>
                        </label>
                        <button type="button" class="btn btn-secondary curator-ratings-sortdir" data-ratings-sort-dir aria-pressed="${sortAsc ? 'true' : 'false'}">${sortDirLabel}</button>
                    </div>`;
    const unrated = sorted.filter((m) => !ratingsIsRated(m.jobs_worked, minJobs)).length;
    // With nothing rated yet there is nothing to show instead, so the list stays open.
    const canFold = unrated > 0 && unrated < sorted.length;
    const folded = canFold && !(state && state.showUnrated);
    const displayedModels = folded ? sorted.filter((m) => ratingsIsRated(m.jobs_worked, minJobs)) : sorted;
    const foldButton = canFold
        ? `<button type="button" class="btn btn-secondary curator-ratings-fold" data-ratings-fold aria-expanded="${folded ? 'false' : 'true'}">${folded ? `Show ${unrated} ${unrated === 1 ? 'model that is' : 'models that are'} not rated yet` : 'Show fewer'}</button>`
        : '';

    const rows = displayedModels.map((m) => {
        const rated = ratingsIsRated(m.jobs_worked, minJobs);
        const name = escapeHtml(String(m.model || ''));
        const status = rated ? '' : '<span class="curator-pill curator-unknown">Not rated yet</span>';
        return `<tr>
                    <td data-label="Model"><div class="curator-ratings-model">${status ? status + ' ' : ''}<span class="curator-ratings-model-name" title="${name}">${name}</span></div></td>
                    <td data-label="Speed" class="curator-costs-num">${escapeHtml(ratingsFormatValue(m.tokens_per_second, 'tokens_per_second'))}</td>
                    <td data-label="Time to finish" class="curator-costs-num">${escapeHtml(ratingsFormatValue(m.median_time_to_finish_s, 'median_time_to_finish_s'))}</td>
                    <td data-label="Jobs finished" class="curator-costs-num">${escapeHtml(ratingsFormatValue(m.jobs_worked, 'jobs_worked'))}</td>
                    <td data-label="Accuracy" class="curator-costs-num">${escapeHtml(ratingsFormatValue(m.accuracy, 'accuracy'))}</td>
                    <td data-label="Completeness" class="curator-costs-num">${escapeHtml(ratingsFormatValue(m.completeness, 'completeness'))}</td>
                    <td data-label="Confirmed findings" class="curator-costs-num">${escapeHtml(ratingsFormatValue(m.findings_confirmed, 'findings_confirmed'))}</td>
                    <td data-label="Hands in no work" class="curator-costs-num">${escapeHtml(ratingsFormatValue(m.no_work, 'no_work'))}</td>
                </tr>`;
    }).join('');

    const cards = displayedModels.map((m) => {
        const rated = ratingsIsRated(m.jobs_worked, minJobs);
        const name = escapeHtml(String(m.model || ''));
        const status = rated ? '<span class="curator-pill curator-ok">Rated</span>' : '<span class="curator-pill curator-unknown">Not rated yet</span>';
        const line = (label, value) => `<div class="curator-ratings-card-row"><span class="curator-ratings-card-label">${label}</span><span class="curator-ratings-card-value">${escapeHtml(value)}</span></div>`;
        return `<article class="curator-ratings-card" aria-label="${name}">
                    <div class="curator-ratings-card-head">
                        <div class="curator-ratings-model-name" title="${name}">${name}</div>
                        ${status}
                    </div>
                    ${line('Speed', ratingsFormatValue(m.tokens_per_second, 'tokens_per_second'))}
                    ${line('Time to finish', ratingsFormatValue(m.median_time_to_finish_s, 'median_time_to_finish_s'))}
                    ${line('Jobs finished', ratingsFormatValue(m.jobs_worked, 'jobs_worked'))}
                    ${line('Accuracy', ratingsFormatValue(m.accuracy, 'accuracy'))}
                    ${line('Completeness', ratingsFormatValue(m.completeness, 'completeness'))}
                    ${line('Confirmed findings', ratingsFormatValue(m.findings_confirmed, 'findings_confirmed'))}
                    ${line('Hands in no work', ratingsFormatValue(m.no_work, 'no_work'))}
                </article>`;
    }).join('');

    const empty = !sorted.length ? `<div class="curator-empty">No model ratings yet. Ratings appear after jobs finish.</div>` : '';
    const minJobsText = minJobs === 'unknown' ? 'enough' : `at least ${minJobs}`;

    return `
                <div class="curator-card curator-ratings">
                    <div class="curator-costs-head">
                        <div>
                            <div class="curator-card-title">Model ratings</div>
                            <div class="curator-muted">Winners are picked from models with ${minJobsText} finished jobs.</div>
                        </div>
                    </div>
                    <div class="curator-subtabs" role="group" aria-label="Ratings period">${periodButtons}</div>
                    <div class="curator-kpi-grid curator-ratings-winners" aria-label="Winners">
                        ${winnerCards}
                    </div>
                    ${empty || `
                    ${sortBar}
                    <div class="curator-table-wrap curator-ratings-table-wrap">
                        <table class="curator-table curator-ratings-table">
                            <thead><tr>${columns.map(heading).join('')}</tr></thead>
                            <tbody>${rows}</tbody>
                        </table>
                    </div>
                    <div class="curator-ratings-cards" aria-label="Model ratings list">
                        ${cards}
                    </div>
                    ${foldButton}`}
                </div>`;
}

if (typeof module !== 'undefined' && module.exports) module.exports = {
    answeringProviders,
    reviewGroups,
    shortModel,
    formatDuration,
    formatUsd,
    formatTokens,
    queuedReasonCategory,
    jobCostPill,
    pricingBadge,
    isActive,
    isQueuedState,
    jobStateLabel,
    jobStateClass,
    continuesBadge,
    nowCounts,
    reviewLabel,
    qualityByModel,
    modelRows,
    successRate,
    modelTableRows,
    reviewBadge,
    providerRows,
    curateBody,
    eventsPath,
    resetCountdown,
    splitJobs,
    nextPollDelay,
    turnedBackBadge,
    landingBadge,
    escapeHtml,
    reviewPillClass,
    renderAiIssues,
    renderCostBreakdown,
    ratingsMetricText,
    ratingsWinnerTitle,
    ratingsMetricKey,
    ratingsFormatValue,
    ratingsSortValue,
    sortRatingsModels,
    ratingsWinnerSummary,
    ratingsMinJobsValue,
    ratingsIsRated,
    ratingsJobsText,
    ratingsSortLabel,
    ratingsPeriodLabel,
    ratingsPeriodValue,
    renderRatingsLoading,
    renderRatingsError,
    renderRatingsPanelHtml,
    providerOf,
    providerBadge,
    providerBreakdown,
    worktreeName,
    lanePriorityLabel,
    commitSubject,
    elapsedText,
    jobTimesLine,
    renderNowItem,
    renderRecentItem,
    renderNowSummary,
    rejectionBlock,
};

if (typeof document !== 'undefined') {
    (function () {
        const ROOT_ID = 'curator-root';
        let loading = false;
        const openJobs = new Set();
        let activeTab = '';
        let pollTimer = null;
        let tickTimer = null;
        let lastPayload = null;
        let errorMessage = '';
        const pendingCancels = new Map();
        const eventsHtml = new Map();
        const eventCursors = new Map();
        const probingRoutes = new Set();
        let routesOpen = false;
        let previewOpen = false;
        let sweepRunning = false;
        // The preview drawer survives the polling re-render: its form values
        // and last results are kept here and restored on every render.
        let previewForm = { kind: '', lane: '', privacy: 'private', needs_vision: false, small_fix: false };
        let previewResultsHtml = '';

        function escapeHtml(value) {
            return String(value == null ? '' : value)
                .replace(/&/g, '&amp;')
                .replace(/</g, '&lt;')
                .replace(/>/g, '&gt;')
                .replace(/"/g, '&quot;')
                .replace(/'/g, '&#39;');
        }

        function resetIn(epochSeconds) {
            const secs = Number(epochSeconds);
            if (!Number.isFinite(secs) || secs <= 0) return '';
            const mins = Math.round((secs * 1000 - Date.now()) / 60000);
            if (mins <= 0) return 'reset due';
            if (mins < 60) return `resets in ${mins}m`;
            return `resets in ${Math.round(mins / 60)}h`;
        }

        async function getJson(path, options) {
            const res = await fetch(`/api/curator/${path}`, options);
            let body = {};
            try { body = await res.json(); } catch (_e) { body = {}; }
            if (!res.ok) {
                const msg = body.error || body.detail || `HTTP ${res.status}`;
                throw new Error(typeof msg === 'string' ? msg : JSON.stringify(msg));
            }
            return body;
        }

        function stateClass(state) {
            if (state === 'ok') return 'curator-ok';
            if (['rate_limited', 'capacity_limited', 'quota_exhausted'].includes(state)) return 'curator-throttled';
            if (!state || state === 'unknown') return 'curator-unknown';
            return 'curator-bad';
        }

        function routeState(row) {
            return row.tool_state || row.text_state || row.state || 'unknown';
        }

        // commitSubject and elapsedText come from the pure section above; they
        // are shared with the node tests and take an injectable clock.

        function relTime(iso) {
            const then = new Date(iso).getTime();
            if (!iso || Number.isNaN(then)) return '';
            const secs = Math.max(0, Math.round((Date.now() - then) / 1000));
            if (secs < 60) return `${secs}s ago`;
            if (secs < 3600) return `${Math.round(secs / 60)}m ago`;
            if (secs < 86400) return `${Math.round(secs / 3600)}h ago`;
            return `${Math.round(secs / 86400)}d ago`;
        }

        function setLiveDot(on) {
            const dot = document.getElementById('curator-live');
            if (dot) dot.classList.toggle('curator-live-on', !!on);
        }

        function setStatus(text) {
            const status = document.getElementById('curator-status');
            if (status) status.textContent = text;
        }

        function updateReviewBadge(health) {
            const badge = document.getElementById('curator-review-badge');
            if (!badge) return;
            const info = reviewBadge(health);
            badge.classList.remove('curator-review-amber', 'curator-review-red');
            if (info.count <= 0) {
                badge.classList.add('d-none');
                badge.textContent = '';
                badge.removeAttribute('title');
                return;
            }
            badge.classList.remove('d-none');
            badge.classList.add(info.level === 'red' ? 'curator-review-red' : 'curator-review-amber');
            badge.textContent = `Awaiting review: ${info.count}`;
            badge.setAttribute('title', info.age_s == null
                ? `${info.count} job(s) awaiting review`
                : `${info.count} job(s) awaiting review, oldest ${formatDuration(info.age_s)}`);
        }

        function renderBanner() {
            if (!errorMessage) return '';
            return `<div class="curator-card"><div class="curator-error">Curator unavailable: ${escapeHtml(errorMessage)}</div></div>`;
        }

        function renderNow(nowJobs, health, summaryCost) {
            if (!nowJobs.length) {
                const summary = renderNowSummary(nowJobs, health || {}, summaryCost);
                return `<div class="curator-card"><div class="curator-card-title">Now</div>${summary}<div class="curator-empty">Nothing running.</div></div>`;
            }
            const rows = nowJobs.map((job) => renderNowItem(job, {
                nowMs: Date.now(),
                cancelPending: pendingCancels.has(job.id),
            })).join('');
            // Queued jobs are never counted as running: the header separates
            // the two counts whenever anything is waiting.
            const counts = nowCounts(nowJobs);
            const title = counts.queued > 0
                ? `Now (${counts.running} running, ${counts.queued} queued)`
                : `Now (${nowJobs.length})`;
            const summary = renderNowSummary(nowJobs, health || {}, summaryCost);
            return `<div class="curator-card"><div class="curator-card-title">${escapeHtml(title)}</div>${summary}${rows}</div>`;
        }

        function renderRecent(recentJobs) {
            if (!recentJobs.length) {
                return `<div class="curator-card"><div class="curator-card-title">Recent jobs</div><div class="curator-empty">No recent jobs.</div></div>`;
            }
            const rows = recentJobs.map((job) => renderRecentItem(job)).join('');
            return `<div class="curator-card"><div class="curator-card-title">Recent jobs (${recentJobs.length})</div><div class="curator-recent-list">${rows}</div></div>`;
        }

        function renderAiIssues(job) {
            const aiIssues = Array.isArray(job && job.ai_issues) ? job.ai_issues : [];
            if (!aiIssues.length) return '';
            const aiIssueList = aiIssues.map((issue) => `<li><span class="curator-pill curator-throttled">${escapeHtml(String(issue.severity))}</span> ${escapeHtml(String(issue.file || ''))}: ${escapeHtml(String(issue.detail || ''))}</li>`).join('');
            return `<div class="curator-detail-block"><div class="curator-detail-label">AI review issues</div><ul class="curator-fixup-list">${aiIssueList}</ul></div>`;
        }

        function renderJobMeta(job) {
            if (!job) return '';
            const rows = [];
            if (job.worktree) {
                rows.push(`<div class="curator-detail-block"><div class="curator-detail-label">Worktree path</div><div class="curator-note curator-path">${escapeHtml(String(job.worktree))}</div></div>`);
            }
            if (job.session_id) {
                rows.push(`<div class="curator-detail-block"><div class="curator-detail-label">Session ID</div><div class="curator-note">${escapeHtml(String(job.session_id))}</div></div>`);
            }
            if (job.brief_summary) {
                rows.push(`<div class="curator-detail-block"><div class="curator-detail-label">Brief summary</div><div class="curator-note">${escapeHtml(String(job.brief_summary))}</div></div>`);
            }
            return rows.join('');
        }

        function renderReviewControls(job) {
            if (!job) return '';
            const id = escapeHtml(job.id);
            const isAwaiting = job.state === 'awaiting_review';
            const review = job.review && job.review.decision;
            const isCommittedPushed = isAwaiting ? false : (review === 'committed_and_pushed' && job.state === 'done');
            if (!isAwaiting && !isCommittedPushed) return '';
            const reviewButtons = isAwaiting
                ? `<button type="button" class="btn btn-secondary curator-review-btn" data-review-decision="accepted" data-review-job="${id}">Approve</button>
                   <button type="button" class="btn btn-secondary curator-review-btn" data-review-decision="accepted_with_fixes" data-review-job="${id}">Request fixup</button>
                   <button type="button" class="btn btn-secondary curator-review-btn" data-review-decision="rejected" data-review-job="${id}">Reject</button>`
                : '';
            const aiReviewButton = `<button type="button" class="btn btn-primary curator-ai-review-btn" data-ai-review-job="${id}">AI Review</button>`;
            return `<div class="curator-detail-block">
                    <div class="curator-detail-label">${isAwaiting ? 'Review this job' : 'AI review'}</div>
                    ${isAwaiting ? `<input type="text" class="curator-review-note-input" data-review-note="${id}" placeholder="Note (optional)" maxlength="500">` : ''}
                    <div class="curator-review-actions">${reviewButtons}${aiReviewButton}</div>
                </div>`;
        }

        function renderFixupReasons(job) {
            const fixups = Array.isArray(job.fixups) ? job.fixups : [];
            if (!fixups.length) return '<div class="curator-muted">No fix-ups.</div>';
            const items = fixups.map((reason) => `<li>${escapeHtml(reason)}</li>`).join('');
            return `<div class="curator-detail-block"><div class="curator-detail-label">Fix-up reasons</div><ul class="curator-fixup-list">${items}</ul></div>`;
        }

        function renderReviewNote(job) {
            const note = job && job.review && job.review.note;
            if (!note) return '';
            return `<div class="curator-detail-block"><div class="curator-detail-label">Review note</div><div class="curator-note">${escapeHtml(note)}</div></div>`;
        }

        function renderLastCommit(job) {
            const subject = commitSubject(job);
            if (!subject) return '<div class="curator-muted">No last commit.</div>';
            return `<div class="curator-detail-block"><div class="curator-detail-label">Last commit</div><div class="curator-note">${escapeHtml(subject)}</div></div>`;
        }

        function eventSummary(event) {
            const p = event.payload || {};
            if (event.type === 'THROTTLE_ROTATE') {
                const next = p.next_native_id ? ` -> ${p.next_native_id}` : '';
                const carried = p.session_id ? ' (session kept)' : '';
                return `${p.native_id || ''} ${p.classification || ''}${next}${carried}`;
            }
            return p.native_id || p.reason || p.detail || p.subject || '';
        }

        function renderEventList(events) {
            if (!events.length) return '<div class="curator-empty">No events.</div>';
            return events.map((event) => `<div class="curator-event">
                    <span class="curator-event-type">${escapeHtml(event.type)}</span>
                    <span class="curator-muted">${escapeHtml(eventSummary(event))}</span>
                    <span class="curator-when" title="${escapeHtml(event.created_at || '')}">${escapeHtml(relTime(event.created_at))}</span>
                </div>`).join('');
        }

        function renderOmittedNote(data, hide) {
            if (!data || !hide) return '';
            const omitted = Number(data.omitted_heartbeats) || 0;
            if (omitted <= 0) return '';
            return `<div class="curator-muted">${omitted} heartbeat tick${omitted === 1 ? '' : 's'} hidden</div>`;
        }

        function findJob(jobId) {
            return ((lastPayload && lastPayload.jobs && lastPayload.jobs.jobs) || [])
                .find((item) => item.id === jobId) || {};
        }

        function renderJobDetail(jobId, box) {
            const job = findJob(jobId);
            const previous = eventsHtml.has(jobId) ? eventsHtml.get(jobId) : null;
            box.innerHTML = `${renderReviewControls(job)}${renderJobMeta(job)}${renderAiIssues(job)}${renderCostBreakdown(job)}${renderFixupReasons(job)}${renderReviewNote(job)}${renderLastCommit(job)}
                <div class="curator-detail-block curator-events-block">
                    <div class="curator-detail-label">Events</div>
                    <div class="curator-event-list">${previous == null ? '<div class="curator-muted">Loading events...</div>' : previous}</div>
                    <div class="curator-events-meta"></div>
                </div>`;
            loadEvents(jobId, box);
        }

        async function loadEvents(jobId, box) {
            const toggle = document.getElementById('curator-show-heartbeats');
            const hide = !(toggle && toggle.checked);
            const cursor = eventCursors.get(jobId);
            const incremental = cursor != null && eventsHtml.has(jobId);
            const after = incremental ? cursor : 0;
            try {
                const data = await getJson(eventsPath(jobId, after || null, hide));
                const events = (data && data.events) || [];
                if (data && data.next_after != null) eventCursors.set(jobId, data.next_after);
                const list = box.querySelector('.curator-event-list');
                const meta = box.querySelector('.curator-events-meta');
                if (!list) return;
                if (!incremental) {
                    list.innerHTML = renderEventList(events);
                } else if (events.length) {
                    // Only a direct placeholder child is removed; a matching
                    // class inside an event row is real content, never a stub.
                    const placeholder = list.querySelector(':scope > .curator-empty, :scope > .curator-muted');
                    if (placeholder) placeholder.remove();
                    list.insertAdjacentHTML('beforeend', renderEventList(events));
                }
                eventsHtml.set(jobId, list.innerHTML);
                if (meta) meta.innerHTML = renderOmittedNote(data, hide);
            } catch (err) {
                const list = box.querySelector('.curator-event-list');
                if (list && !incremental) {
                    list.innerHTML = `<div class="curator-error">${escapeHtml(err.message)}</div>`;
                }
            }
        }

        function toggleJob(jobId) {
            const box = document.getElementById(`curator-events-${jobId}`);
            if (!box) return;
            if (openJobs.has(jobId)) {
                openJobs.delete(jobId);
                box.classList.add('d-none');
                box.innerHTML = '';
                return;
            }
            openJobs.add(jobId);
            box.classList.remove('d-none');
            renderJobDetail(jobId, box);
        }

        async function restoreOpenJobs() {
            for (const jobId of Array.from(openJobs)) {
                const box = document.getElementById(`curator-events-${jobId}`);
                if (!box) {
                    openJobs.delete(jobId);
                    continue;
                }
                box.classList.remove('d-none');
                renderJobDetail(jobId, box);
            }
        }

        function formatPoints(points) {
            const n = Number(points) || 0;
            const fixed = n.toFixed(1);
            return n > 0 ? `+${fixed}` : fixed;
        }

        function formatExpectedMinutes(value) {
            if (value == null || value === '') return '-';
            const n = Number(value);
            if (!Number.isFinite(n)) return '-';
            return String(n);
        }

        function renderModels(trackRecord, jobs, pricingSummary) {
            const rows = modelTableRows(trackRecord, jobs);
            const shown = new Set(rows.map((row) => row.model));
            const others = ((trackRecord && trackRecord.models) || []).filter((row) => !shown.has(row.model) && (Number(row.jobs) || 0) > 0);
            const othersLine = others.length
                ? `<div class="curator-muted" style="margin-top:0.5rem">${others.length} other model${others.length === 1 ? '' : 's'} tried on our jobs without finishing one.</div>`
                : '';
            if (!rows.length) {
                return `<div class="curator-card"><div class="curator-card-title">Models on our jobs</div><div class="curator-empty">No model track record yet.</div></div>`;
            }
            const body = rows.map((row) => {
                const modelId = String(row.model || '');
                const matchingJob = (jobs || []).find((j) => shortModel(j && j.model) === modelId.toLowerCase() && j.model);
                const fullModelId = matchingJob ? String(matchingJob.model) : modelId;
                const pricing = pricingForModel(pricingSummary, fullModelId) || pricingForModel(pricingSummary, modelId);
                return `<tr>
                    <td class="curator-model"><button type="button" class="curator-model-link curator-model-link-table" data-model-id="${escapeHtml(fullModelId)}" title="${escapeHtml(fullModelId)}">${escapeHtml(row.model)}</button>${row.is_local ? ' <span class="curator-pill curator-ok">local</span>' : ''}</td>
                    <td>${row.jobs}</td>
                    <td>${row.finished}</td>
                    <td>${row.success_rate == null ? '-' : `${row.success_rate}%`}</td>
                    <td>${row.fallthroughs}</td>
                    <td>${escapeHtml(formatExpectedMinutes(row.expected_minutes_per_finished_job))}</td>
                    <td>${pricingBadge(pricing)}</td>
                    <td>${row.accepted}</td>
                    <td>${row.with_fixes}</td>
                    <td>${row.rejected}</td>
                    <td>${escapeHtml(formatPoints(row.points))}</td>
                </tr>`;
            }).join('');
            return `<div class="curator-card"><div class="curator-card-title">Models on our jobs (${rows.length})</div>
                <div class="curator-table-wrap"><table class="curator-table curator-models-table">
                <thead><tr><th>Model</th><th>Jobs</th><th>Finished</th><th>Success rate</th><th>Fall-throughs</th><th>Minutes per finished job (expected)</th><th>Paid Rate / Providers</th><th>Accepted</th><th>With fixes</th><th>Rejected</th><th>Ranking points</th></tr></thead>
                <tbody>${body}</tbody></table></div>${othersLine}</div>`;
        }

        function providerStatusClass(status) {
            if (status === 'ok') return 'curator-ok';
            if (status === 'degraded') return 'curator-throttled';
            if (status === 'exhausted') return 'curator-bad';
            return 'curator-unknown';
        }

        function renderProviders(providerStatus) {
            const rows = providerRows(providerStatus);
            if (!rows.length) {
                return `<div class="curator-card"><div class="curator-card-title">Providers</div><div class="curator-empty">No provider data yet. Refresh the catalog to discover providers.</div></div>`;
            }
            const items = rows.map((row) => {
                const badges = row.problems.map((problem) => {
                    const label = problem.state.replace(/_/g, ' ');
                    const withReset = (problem.state === 'rate_limited' || problem.state === 'quota_exhausted') && row.earliest_reset
                        ? ` / ${escapeHtml(resetCountdown(row.earliest_reset))}`
                        : '';
                    return `<span class="curator-pill curator-throttled">${escapeHtml(label)}: ${problem.count}${withReset}</span>`;
                }).join(' ');
                const caveat = row.vision_caveat
                    ? `<div class="curator-muted curator-provider-caveat">${escapeHtml(row.vision_caveat)}</div>`
                    : '';
                return `<div class="curator-provider-item">
                        <div class="curator-provider-line1">
                            <span class="curator-model">${escapeHtml(row.label)}</span>
                            <span class="curator-pill ${providerStatusClass(row.status)}">${escapeHtml(row.status)}</span>
                            <span class="curator-muted">${row.ok}/${row.total} ok</span>
                            <span class="curator-muted">${row.free} free</span>
                        </div>
                        <div class="curator-provider-line2">${badges || '<span class="curator-muted">no problems</span>'}</div>
                        ${caveat}
                    </div>`;
            }).join('');
            return `<div class="curator-card"><div class="curator-card-title">Providers (${rows.length})</div><div class="curator-providers-grid">${items}</div></div>`;
        }

        function renderPreview() {
            const kinds = ['frontend_ui', 'backend_agentic', 'tests_ci', 'reasoning_planning',
                'vision_research', 'long_context', 'writing'];
            const selected = (value) => (previewForm.kind === value ? ' selected' : '');
            const kindOptions = [`<option value=""${selected('')}>auto</option>`]
                .concat(kinds.map((kind) => `<option value="${kind}"${selected(kind)}>${kind}</option>`)).join('');
            const laneSelected = (lane) => (String(previewForm.lane) === String(lane) ? ' selected' : '');
            const laneOptions = [`<option value=""${laneSelected('')}>default</option>`]
                .concat([0, 1, 2, 3, 4, 5, 6, 7, 8, 9].map((lane) => `<option value="${lane}"${laneSelected(lane)}>${lane}</option>`)).join('');
            const privacySelected = (value) => (previewForm.privacy === value ? ' selected' : '');
            return `<details class="curator-card curator-details curator-preview"${previewOpen ? ' open' : ''}>
                    <summary class="curator-summary">Preview routing</summary>
                    <div class="curator-details-body">
                        <div class="curator-preview-form">
                            <label class="curator-preview-field">Kind
                                <select id="curator-preview-kind">${kindOptions}</select>
                            </label>
                            <label class="curator-preview-field">Lane
                                <select id="curator-preview-lane">${laneOptions}</select>
                            </label>
                            <label class="curator-preview-field">Privacy
                                <select id="curator-preview-privacy">
                                    <option value="private"${privacySelected('private')}>private</option>
                                    <option value="dev"${privacySelected('dev')}>dev</option>
                                </select>
                            </label>
                            <label class="curator-preview-check"><input type="checkbox" id="curator-preview-vision"${previewForm.needs_vision ? ' checked' : ''}> needs vision</label>
                            <label class="curator-preview-check"><input type="checkbox" id="curator-preview-smallfix"${previewForm.small_fix ? ' checked' : ''}> small fix</label>
                            <button type="button" class="btn btn-primary" id="curator-preview-run">Preview routing</button>
                        </div>
                        <div id="curator-preview-results" class="curator-preview-results">${previewResultsHtml}</div>
                    </div>
                </details>`;
        }

        function renderProviderOverview(providerOverview) {
            const providers = (providerOverview && providerOverview.providers) || [];
            if (!providers.length) {
                return `<div class="curator-card"><div class="curator-card-title">Provider Overview (Direct Probes)</div><div class="curator-empty">No provider overview data yet. Run probes or wait for availability loop.</div></div>`;
            }
            const items = providers.map((provider) => {
                const status = provider.direct_probe_status || 'unknown';
                const statusClass = status === 'open_now' ? 'curator-ok' :
                    (status === 'slow' ? 'curator-throttled' :
                    (status === 'closed_until' ? 'curator-bad' : 'curator-unknown'));
                const nextCheck = provider.next_check_time
                    ? ` / next check: ${escapeHtml(new Date(provider.next_check_time * 1000).toLocaleTimeString())}`
                    : '';
                const lastCheck = provider.last_direct_check
                    ? ` / last: ${escapeHtml(new Date(provider.last_direct_check * 1000).toLocaleTimeString())}`
                    : '';
                const lastAnswer = provider.last_direct_answer
                    ? ` / answer: ${escapeHtml(provider.last_direct_answer)}`
                    : '';
                const closedUntil = provider.closed_until
                    ? ` / closed until: ${escapeHtml(new Date(provider.closed_until * 1000).toLocaleTimeString())}`
                    : '';
                return `<div class="curator-provider-item">
                        <div class="curator-provider-line1">
                            <span class="curator-model">${escapeHtml(provider.label || provider.provider)}</span>
                            <span class="curator-pill ${statusClass}">${escapeHtml(status)}</span>
                            <span class="curator-muted">${provider.free_routes || 0} free, ${provider.free_tier_routes || 0} free-tier</span>
                        </div>
                        <div class="curator-provider-line2 curator-muted">
                            ${provider.routes_count || 0} routes total${lastCheck}${lastAnswer}${nextCheck}${closedUntil}
                        </div>
                    </div>`;
            }).join('');
            return `<div class="curator-card"><div class="curator-card-title">Provider Overview (Direct Probes)</div><div class="curator-providers-grid">${items}</div></div>`;
        }

        function renderPreviewResults(data, container) {
            if (!container) return;
            const ranked = (data && data.ranked) || [];
            if (!ranked.length) {
                container.innerHTML = '<div class="curator-empty">No routes match these constraints.</div>';
                return;
            }
            container.innerHTML = ranked.map((candidate, index) => {
                const reasons = Array.isArray(candidate.reasons) ? candidate.reasons : [];
                const context = candidate.context_tokens
                    ? `<span class="curator-muted">${Math.round(Number(candidate.context_tokens) / 1000)}k ctx</span>`
                    : '';
                const vision = candidate.vision ? '<span class="curator-pill curator-fixup">vision</span>' : '';
                const caveat = candidate.vision_caveat
                    ? `<div class="curator-muted curator-provider-caveat">${escapeHtml(candidate.vision_caveat)}</div>`
                    : '';
                return `<div class="curator-preview-item">
                        <div class="curator-preview-line1">
                            <span class="curator-preview-rank">#${index + 1}</span>
                            <span class="curator-model">${escapeHtml(candidate.native_id)}</span>
                            <span class="curator-pill ${candidate.free ? 'curator-ok' : 'curator-throttled'}">${candidate.free ? 'free' : 'paid'}</span>
                            ${context}
                            ${vision}
                            <span class="curator-muted">score ${escapeHtml(String(candidate.score))}</span>
                        </div>
                        <ul class="curator-fixup-list">${reasons.map((reason) => `<li>${escapeHtml(reason)}</li>`).join('')}</ul>
                        ${caveat}
                    </div>`;
            }).join('');
        }

        let inspectorModelId = '';
        let inspectorLoading = false;
        let activeSubtab = 'jobs';
        let inspectorError = '';
        let inspectorData = null;

        function renderModelInspector() {
            if (!inspectorModelId) return '';
            return `<div class="curator-card curator-inspector" id="curator-model-inspector">
                <div class="curator-inspector-header">
                    <div class="curator-card-title">Model Inspector</div>
                    <div class="curator-inspector-actions">
                        <span class="curator-muted" id="curator-inspector-status"></span>
                        <button type="button" class="btn btn-secondary curator-inspector-close" id="curator-inspector-close">Close</button>
                    </div>
                </div>
                <div id="curator-inspector-body" class="curator-inspector-body"></div>
            </div>`;
        }

        function clearChildren(node) {
            while (node && node.firstChild) node.removeChild(node.firstChild);
        }

        function appendText(parent, tag, text, className) {
            const el = document.createElement(tag);
            if (className) el.className = className;
            el.textContent = text == null ? '' : String(text);
            parent.appendChild(el);
            return el;
        }

        function appendPill(parent, text, className, title) {
            const el = document.createElement('span');
            el.className = `curator-pill ${className || ''}`.trim();
            el.textContent = text;
            if (title) el.title = title;
            parent.appendChild(el);
            return el;
        }

        function appendKvRow(tbody, label, value) {
            const tr = document.createElement('tr');
            const th = document.createElement('th');
            th.textContent = label;
            const td = document.createElement('td');
            if (value instanceof Node) td.appendChild(value);
            else td.textContent = value == null || value === '' ? '--' : String(value);
            tr.appendChild(th);
            tr.appendChild(td);
            tbody.appendChild(tr);
        }

        function renderInspectorBody() {
            const body = document.getElementById('curator-inspector-body');
            const status = document.getElementById('curator-inspector-status');
            if (!body) return;
            clearChildren(body);
            if (status) status.textContent = inspectorLoading ? 'Loading...' : '';
            if (inspectorError) {
                appendText(body, 'div', inspectorError, 'curator-error');
                return;
            }
            if (inspectorLoading && !inspectorData) {
                appendText(body, 'div', 'Loading model details...', 'curator-muted');
                return;
            }
            const data = inspectorData;
            if (!data) {
                appendText(body, 'div', 'No model selected.', 'curator-muted');
                return;
            }
            const card = data.model_card || {};
            const usage = data.live_usage || {};
            const comparison = Array.isArray(data.comparison) ? data.comparison : [];

            // Model Card
            const cardSection = document.createElement('div');
            cardSection.className = 'curator-inspector-section';
            appendText(cardSection, 'div', 'Model Card (Published Specs)', 'curator-detail-label');
            const kv = document.createElement('table');
            kv.className = 'curator-table curator-inspector-kv';
            const kvBody = document.createElement('tbody');
            appendKvRow(kvBody, 'Display name', card.name || inspectorModelId);
            appendKvRow(kvBody, 'Canonical slug', card.canonical_key || '');
            appendKvRow(kvBody, 'Family', card.family || '');
            appendKvRow(kvBody, 'Released', card.released_at || '');
            appendKvRow(kvBody, 'Published context', card.context_tokens != null ? String(card.context_tokens) : '--');
            appendKvRow(kvBody, 'Max output tokens', card.output_tokens != null ? String(card.output_tokens) : '--');
            const caps = [];
            const modalities = Array.isArray(card.modalities) ? card.modalities : [];
            modalities.forEach((m) => caps.push(String(m)));
            const capabilities = card.capabilities && typeof card.capabilities === 'object' ? card.capabilities : {};
            Object.keys(capabilities).forEach((k) => { if (capabilities[k]) caps.push(k); });
            const capsCell = document.createElement('div');
            capsCell.className = 'curator-inspector-caps';
            if (caps.length) {
                caps.forEach((c) => appendPill(capsCell, c, 'curator-fixup'));
            } else {
                capsCell.textContent = '--';
            }
            appendKvRow(kvBody, 'Modalities / capabilities', capsCell);
            kv.appendChild(kvBody);
            cardSection.appendChild(kv);
            if (card.description) {
                const desc = document.createElement('p');
                desc.className = 'curator-note curator-inspector-desc';
                desc.textContent = String(card.description);
                cardSection.appendChild(desc);
            }
            body.appendChild(cardSection);

            // Providers table
            const provSection = document.createElement('div');
            provSection.className = 'curator-inspector-section';
            appendText(provSection, 'div', 'Providers & Cross-Provider Cost Table', 'curator-detail-label');
            const providers = Array.isArray(card.providers) ? card.providers : [];
            if (!providers.length) {
                appendText(provSection, 'div', 'No provider rows.', 'curator-muted');
            } else {
                const wrap = document.createElement('div');
                wrap.className = 'curator-table-wrap';
                const table = document.createElement('table');
                table.className = 'curator-table';
                const thead = document.createElement('thead');
                const hr = document.createElement('tr');
                ['Provider', 'Model ID', 'Tier', 'Input $/1M', 'Output $/1M', 'Cache Read $/1M', 'Last Observed'].forEach((h) => {
                    const th = document.createElement('th'); th.textContent = h; hr.appendChild(th);
                });
                thead.appendChild(hr);
                table.appendChild(thead);
                const tb = document.createElement('tbody');
                providers.forEach((p) => {
                    const tr = document.createElement('tr');
                    const add = (val, cls) => { const td = document.createElement('td'); if (cls) td.className = cls; td.textContent = val; tr.appendChild(td); };
                    add(String(p.provider_id || ''), '');
                    add(String(p.native_id || ''), 'curator-model');
                    const tierTd = document.createElement('td');
                    appendPill(tierTd, p.free ? 'FREE' : 'PAID', p.free ? 'curator-ok' : 'curator-throttled');
                    tr.appendChild(tierTd);
                    add(p.price_in_usd_per_1m != null ? formatUsd(p.price_in_usd_per_1m) : '--', '');
                    add(p.price_out_usd_per_1m != null ? formatUsd(p.price_out_usd_per_1m) : '--', '');
                    add(p.price_cache_read_usd_per_1m != null ? formatUsd(p.price_cache_read_usd_per_1m) : '--', '');
                    add(p.price_observed_at ? String(p.price_observed_at) : '--', 'curator-muted');
                    tb.appendChild(tr);
                });
                table.appendChild(tb);
                wrap.appendChild(table);
                provSection.appendChild(wrap);
            }
            body.appendChild(provSection);

            // Comparison
            const cmpSection = document.createElement('div');
            cmpSection.className = 'curator-inspector-section';
            appendText(cmpSection, 'div', 'Model Card vs. Our Live Usage', 'curator-detail-label');
            if (!comparison.length) {
                appendText(cmpSection, 'div', 'No comparison data.', 'curator-muted');
            } else {
                const wrap = document.createElement('div');
                wrap.className = 'curator-table-wrap';
                const table = document.createElement('table');
                table.className = 'curator-table';
                const thead = document.createElement('thead');
                const hr = document.createElement('tr');
                ['Aspect', 'Model Card', 'Live Usage', 'Delta'].forEach((h) => { const th = document.createElement('th'); th.textContent = h; hr.appendChild(th); });
                thead.appendChild(hr); table.appendChild(thead);
                const tb = document.createElement('tbody');
                comparison.forEach((row) => {
                    const tr = document.createElement('tr');
                    const aspect = row && row.aspect ? String(row.aspect) : '';
                    const tdA = document.createElement('td'); tdA.textContent = aspect; tr.appendChild(tdA);
                    const tdM = document.createElement('td'); tdM.className = 'curator-note'; tdM.textContent = formatComparisonValue(row ? row.model_card : null); tr.appendChild(tdM);
                    const tdL = document.createElement('td'); tdL.className = 'curator-note'; tdL.textContent = formatComparisonValue(row ? row.live_usage : null); tr.appendChild(tdL);
                    const tdD = document.createElement('td'); tdD.className = 'curator-note'; tdD.textContent = formatComparisonValue(row ? row.delta : null); tr.appendChild(tdD);
                    tb.appendChild(tr);
                });
                table.appendChild(tb); wrap.appendChild(table); cmpSection.appendChild(wrap);
            }
            body.appendChild(cmpSection);

            // Recent jobs
            const jobsSection = document.createElement('div');
            jobsSection.className = 'curator-inspector-section';
            appendText(jobsSection, 'div', 'Recent Jobs on this model', 'curator-detail-label');
            const recentJobs = Array.isArray(usage.recent_jobs) ? usage.recent_jobs : [];
            if (!recentJobs.length) {
                appendText(jobsSection, 'div', 'No recent jobs found for this model.', 'curator-muted');
            } else {
                const ul = document.createElement('ul');
                ul.className = 'curator-fixup-list';
                recentJobs.forEach((j) => {
                    const li = document.createElement('li');
                    const title = j && j.title ? String(j.title) : String(j && j.id || '');
                    const state = j && j.state ? String(j.state) : '';
                    const tok = j && j.tokens_total != null ? `${formatTokens(j.tokens_total)} tok` : '';
                    const cost = j && j.would_have_cost_usd != null ? `~${formatUsd(j.would_have_cost_usd)} commercial` : '';
                    const bits = [title, state, tok, cost].filter(Boolean);
                    li.textContent = bits.join(' - ');
                    ul.appendChild(li);
                });
                jobsSection.appendChild(ul);
            }
            body.appendChild(jobsSection);
        }

        function formatComparisonValue(value) {
            if (value === null || value === undefined) return '--';
            if (typeof value === 'string') return value;
            if (typeof value === 'number' || typeof value === 'boolean') return String(value);
            if (Array.isArray(value)) return value.map((v) => formatComparisonValue(v)).join(', ');
            if (typeof value === 'object') {
                try { return JSON.stringify(value); } catch (_e) { return String(value); }
            }
            return String(value);
        }

        async function openModelInspector(modelId) {
            inspectorModelId = String(modelId || '');
            inspectorLoading = true;
            inspectorError = '';
            inspectorData = null;
            // ensure inspector exists in DOM
            const root = document.getElementById(ROOT_ID);
            if (root) {
                const existing = document.getElementById('curator-model-inspector');
                if (!existing) {
                    root.insertAdjacentHTML('afterbegin', renderModelInspector());
                } else {
                    existing.classList.remove('d-none');
                }
            }
            renderInspectorBody();
            const inspector = document.getElementById('curator-model-inspector');
            if (inspector) inspector.scrollIntoView({ block: 'nearest' });
            try {
                const data = await getJson(`models/detail?model=${encodeURIComponent(inspectorModelId)}`);
                inspectorData = data;
            } catch (err) {
                inspectorError = err && err.message ? err.message : String(err);
            } finally {
                inspectorLoading = false;
                renderInspectorBody();
            }
        }

        function closeModelInspector() {
            inspectorModelId = '';
            inspectorLoading = false;
            inspectorError = '';
            inspectorData = null;
            const el = document.getElementById('curator-model-inspector');
            if (el) el.remove();
        }

        function renderKpiBar(jobs, health, costs, providerStatus, waiting) {
            const breakdown = providerBreakdown(jobs, health);
            // Everything Curator ever did. The jobs of the overview are only the open ones,
            // so their sum fell back to $0.00 whenever they finished.
            const overall = costs && costs.overall;
            const totalTok = Number(overall && overall.tokens && overall.tokens.total) || 0;
            const { answering, free: freeProviders } = answeringProviders(providerStatus);
            const totalJobs = (jobs || []).length;
            const runningSub = breakdown.running.length
                ? breakdown.running.map((r) => `${escapeHtml(r.provider)}: ${r.count}`).join(' · ')
                : 'Idle';
            const queuedCard = breakdown.queued > 0
                ? `<button type="button" class="curator-kpi curator-kpi-btn curator-kpi-teal curator-queued-summary-btn" data-queued-summary="1" aria-expanded="false" title="Click for queued reasons">
                    <span class="curator-kpi-label">Queued</span>
                    <span class="curator-kpi-value">${breakdown.queued}</span>
                    <span class="curator-kpi-sub">Click for reasons</span>
                   </button>`
                : `<div class="curator-kpi">
                    <span class="curator-kpi-label">Queued</span>
                    <span class="curator-kpi-value">0</span>
                    <span class="curator-kpi-sub">Queue clear</span>
                   </div>`;
            const reviewCls = breakdown.awaitingReview > 0 ? 'curator-kpi curator-kpi-amber' : 'curator-kpi';
            return `<div class="curator-kpi-grid" aria-label="Curator overview">
                <div class="curator-kpi ${breakdown.runningTotal > 0 ? 'curator-kpi-active' : ''}">
                    <span class="curator-kpi-label">Running</span>
                    <span class="curator-kpi-value">${breakdown.runningTotal}</span>
                    <span class="curator-kpi-sub">${runningSub}</span>
                </div>
                ${queuedCard}
                <div class="${reviewCls}">
                    <span class="curator-kpi-label">Awaiting Review</span>
                    <span class="curator-kpi-value">${breakdown.awaitingReview}</span>
                    <span class="curator-kpi-sub">${totalJobs} recent tracked</span>
                </div>
                <div class="curator-kpi curator-kpi-green">
                    <span class="curator-kpi-label">Est. Cloud Saved (all time)</span>
                    <span class="curator-kpi-value">${overall ? escapeHtml(formatUsd(Number(overall.saved_usd) || 0)) : '--'}</span>
                    <span class="curator-kpi-sub">${waiting ? 'Loading...' : overall ? `${escapeHtml(formatTokens(totalTok))} tokens · ${escapeHtml(formatUsd(Number(overall.paid_usd) || 0))} spend` : 'Could not be read just now'}</span>
                </div>
                <div class="curator-kpi">
                    <span class="curator-kpi-label">Providers</span>
                    <span class="curator-kpi-value">${waiting ? '--' : `${answering}/${freeProviders}`}</span>
                    <span class="curator-kpi-sub">${waiting ? 'Loading...' : 'Free ones answering now'}</span>
                </div>
            </div>`;
        }

        function renderSubtabs(parts, providerStatus, trackRecord, costsData, ratingsData, waiting) {
            const jobsCount = (parts.now || []).length + (parts.recent || []).length;
            const modelsCount = ((trackRecord && trackRecord.models) || []).length;
            const provCount = ((providerStatus && providerStatus.providers) || []).length;
            const costsCount = (costsData && costsData.overall && costsData.overall.attempts) ? costsData.overall.attempts : 0;
            const ratingsCount = (ratingsData && typeof ratingsData.count === 'number') ? ratingsData.count : ((trackRecord && trackRecord.models) || []).length;
            const tabBtn = (id, label, count) => `<button type="button" class="curator-subtab ${activeSubtab === id ? 'active' : ''}" data-curator-subtab="${id}">${label}${waiting && id !== 'jobs' ? '' : ` <span class="curator-subtab-count">${count}</span>`}</button>`;
            return `<div class="curator-subtabs" role="tablist" aria-label="Curator sections">
                ${tabBtn('jobs', 'Jobs', jobsCount)}
                ${tabBtn('models', 'Models & Pricing', modelsCount)}
                ${tabBtn('ratings', 'Ratings', ratingsCount)}
                ${tabBtn('providers', 'Providers & Routing', provCount)}
                ${tabBtn('costs', 'Costs', costsCount)}
                <button type="button" class="curator-subtab ${activeSubtab === 'work' ? 'active' : ''}" data-curator-subtab="work">Work done</button>
                <button type="button" class="curator-subtab ${activeSubtab === 'lessons' ? 'active' : ''}" data-curator-subtab="lessons">Learned</button>
            </div>`;
        }

        /** Redraw the page, keeping panels that load their own numbers and may be in use. */
        function drawAll(root, payload) {
            const costs = root.querySelector('[data-curator-panel="costs"]');
            const ratings = root.querySelector('[data-curator-panel="ratings"]');
            const learned = root.querySelector('[data-curator-panel="lessons"]');
            const work = root.querySelector('[data-curator-panel="work"]');
            root.innerHTML = renderAll(payload);
            if (learned && learned.childElementCount) {
                learned.classList.toggle('d-none', activeSubtab !== 'lessons');
                root.querySelector('[data-curator-panel="lessons"]').replaceWith(learned);
            }
            if (work && work.childElementCount) {
                work.classList.toggle('d-none', activeSubtab !== 'work');
                const workPanel = root.querySelector('[data-curator-panel="work"]');
                workPanel.replaceWith(work);
                // The kept panel may hold stale numbers; redraw from current state.
                if (activeSubtab === 'work' && window.CuratorWork && typeof window.CuratorWork.show === 'function') {
                    window.CuratorWork.show(workPanel);
                }
            } else if (activeSubtab === 'work' && window.CuratorWork && typeof window.CuratorWork.load === 'function') {
                window.CuratorWork.load(root.querySelector('[data-curator-panel="work"]'));
            }
            if (costs && costs.childElementCount) {
                costs.classList.toggle('d-none', activeSubtab !== 'costs');
                root.querySelector('[data-curator-panel="costs"]').replaceWith(costs);
            } else if (activeSubtab === 'costs') {
                loadCosts(true);
            }
            if (ratings && ratings.childElementCount) {
                ratings.classList.toggle('d-none', activeSubtab !== 'ratings');
                root.querySelector('[data-curator-panel="ratings"]').replaceWith(ratings);
            } else if (activeSubtab === 'ratings') {
                loadRatings(true);
            }
        }

        function showSubtab(id) {
            activeSubtab = id;
            const root = document.getElementById(ROOT_ID);
            if (!root) return;
            root.querySelectorAll('[data-curator-subtab]').forEach((b) => b.classList.toggle('active', b.getAttribute('data-curator-subtab') === id));
            root.querySelectorAll('[data-curator-panel]').forEach((p) => p.classList.toggle('d-none', p.getAttribute('data-curator-panel') !== id));
        }

        function reviewLink(review) {
            const title = escapeHtml((review.title || '').trim() || review.job_id);
            const size = `+${Number(review.additions) || 0} -${Number(review.deletions) || 0}`;
            const age = review.updated_at ? ` | ${escapeHtml(relTime(review.updated_at))}` : '';
            return `<a class="curator-review-queue-item" href="/curator/review/${encodeURIComponent(review.job_id)}">
                        <span class="curator-review-queue-title">${title}</span>
                        <span class="curator-review-queue-meta">${size}${age}</span></a>`;
        }

        // The jobs under review at the top of the page: links to the review page.
        async function loadAndRenderReviewQueue() {
            const container = document.getElementById('curator-review-queue');
            if (!container) return;
            let reviews = [];
            try {
                reviews = (await getJson('reviews?state=waiting')).reviews || [];
            } catch (_err) {
                reviews = [];
            }
            container.classList.toggle('d-none', !reviews.length);
            const { person, curator } = reviewGroups(reviews);
            container.innerHTML = [[`Waiting for your review (${person.length})`, person],
                [`Curator is reviewing (${curator.length}), nothing for you to do`, curator]]
                .filter(([, group]) => group.length)
                .map(([heading, group]) => `<div class="curator-review-queue-header">${heading}</div>
                <div class="curator-review-queue-list">${group.map(reviewLink).join('')}</div>`).join('');
        }

        function renderAll(payload) {
            const jobs = (payload.jobs && payload.jobs.jobs) || [];
            const parts = splitJobs(jobs);
            const routes = (payload.routes && payload.routes.routes) || [];
            const jobsSummary = (payload.jobs && payload.jobs.summary) || null;
            const costSummary = (jobsSummary && jobsSummary.cost) ? jobsSummary.cost : null;
            const pricingSummary = payload.pricingSummary || { models: [] };
            const health = payload.health || {};
            const providerStatus = payload.providerStatus || {};
            const trackRecord = payload.trackRecord || {};
            const costsData = payload.costs || null;
            const ratingsData = payload.ratings || null;
            const providerOverview = payload.providerOverview || {};
            return renderBanner()
                + `<div id="curator-review-queue" class="curator-review-queue d-none"></div>`
                + renderKpiBar(jobs, health, costsData, providerStatus, payload.firstLook)
                + renderSubtabs(parts, providerStatus, trackRecord, costsData, ratingsData, payload.firstLook)
                + renderModelInspector()
                + `<div class="curator-panel ${activeSubtab === 'jobs' ? '' : 'd-none'}" data-curator-panel="jobs">
                    ${renderNow(parts.now, health, costSummary)}
                    ${renderRecent(parts.recent)}
                </div>
                <div class="curator-panel ${activeSubtab === 'models' ? '' : 'd-none'}" data-curator-panel="models">
                    ${renderModels(trackRecord, jobs, pricingSummary)}
                </div>
                <div class="curator-panel ${activeSubtab === 'ratings' ? '' : 'd-none'}" data-curator-panel="ratings"></div>
                <div class="curator-panel ${activeSubtab === 'providers' ? '' : 'd-none'}" data-curator-panel="providers">
                    ${renderProviders(providerStatus)}
                    ${renderProviderOverview(providerOverview)}
                    ${renderPreview()}
                    ${renderRoutes(health, routes, pricingSummary)}
                </div>
                <div class="curator-panel ${activeSubtab === 'costs' ? '' : 'd-none'}" data-curator-panel="costs"></div>
                <div class="curator-panel ${activeSubtab === 'work' ? '' : 'd-none'}" data-curator-panel="work"></div>
                <div class="curator-panel ${activeSubtab === 'lessons' ? '' : 'd-none'}" data-curator-panel="lessons"></div>`;
        }

        function renderRoutes(health, rows, pricingSummary) {
            const list = rows || [];
            const sorted = list.slice().sort((a, b) => (Number(b.free) - Number(a.free))
                || String(a.provider).localeCompare(String(b.provider))
                || String(a.native_id).localeCompare(String(b.native_id)));
            const body = sorted.map((row) => {
                const state = routeState(row);
                const eligible = row.job_eligible ? 'jobs' : (row.chat_eligible ? 'chat' : '-');
                const probing = probingRoutes.has(row.route_id);
                const probeLabel = probing ? 'Probing...' : 'Probe';
                const pricing = pricingForModel(pricingSummary, row.native_id || row.model || '');
                const modelId = String(row.native_id || row.model || '');
                return `<tr>
                    <td class="curator-model"><button type="button" class="curator-model-link curator-model-link-table" data-model-id="${escapeHtml(modelId)}" title="${escapeHtml(modelId)}">${escapeHtml(row.native_id)}</button></td>
                    <td>${escapeHtml(row.provider)}</td>
                    <td>${row.free ? 'free' : 'paid'}</td>
                    <td>${pricingBadge(pricing)}</td>
                    <td><span class="curator-pill ${stateClass(state)}">${escapeHtml(state)}</span></td>
                    <td>${escapeHtml(eligible)}</td>
                    <td class="curator-muted">${escapeHtml(resetIn(row.reset_at))}</td>
                    <td><button type="button" class="btn btn-secondary curator-probe-btn" data-probe-route="${escapeHtml(row.route_id)}"${probing ? ' disabled' : ''}>${probeLabel}</button></td>
                </tr>`;
            }).join('');
            const table = sorted.length
                ? `<div class="curator-table-wrap"><table class="curator-table">
                    <thead><tr><th>Model</th><th>Provider</th><th>Tier</th><th>Paid Rate / Providers</th><th>Probe</th><th>Eligible</th><th>Reset</th><th></th></tr></thead>
                    <tbody>${body}</tbody></table></div>`
                : '<div class="curator-empty">No routes yet. Use Refresh catalog to discover OpenCode, online and local models.</div>';
            const auth = health && health.auth ? 'token required' : 'loopback only';
            const version = health && health.version ? health.version : '';
            const db = health && health.db ? health.db : '';
            const healthCard = `<div class="curator-card curator-card-inner"><div class="curator-card-title">Service</div>
                <div class="curator-meta">alpaca-curator ${escapeHtml(version)} / ${escapeHtml(auth)} / store <code>${escapeHtml(db)}</code></div></div>`;
            return `<details class="curator-card curator-details"${routesOpen ? ' open' : ''}>
                <summary class="curator-summary">Routes and service</summary>
                <div class="curator-details-body">
                    ${healthCard}
                    <div class="curator-card curator-card-inner"><div class="curator-card-title">Routes (${sorted.length})</div>${table}</div>
                </div>
            </details>`;
        }

        // ==================== COSTS VIEW ====================
        let costsChart = null;
        let costsState = {
            period: '7d', // 'today', '7d', '30d', 'all', 'custom'
            breakdown: 'day', // 'day', 'week', 'month', 'model', 'provider', 'project', 'job', 'kind'
            fromDate: null,
            toDate: null,
            filter: null, // { type: 'model'|'day'|..., value: '...' }
            modelColors: new Map(),
            sortColumn: null, // 'group'|'would_have_cost_usd'|'paid_usd'|'tokens'|'attempts'|'jobs'|'share'
            sortAsc: true,
            showAll: false,
        };

        let ratingsState = {
            period: '30',
            sortColumn: 'accuracy',
            sortAsc: false,
            showUnrated: false,
        };
        let ratingsRequest = 0;
        const COSTS_PALETTE = [
            '#0ea5e9', '#22c55e', '#f59e0b', '#ef4444', '#a855f7', '#ec4899',
            '#14b8a6', '#f97316', '#84cc16', '#6366f1', '#eab308', '#06b6d4',
        ];

        function getModelColor(modelName) {
            if (!costsState.modelColors.has(modelName)) {
                const idx = costsState.modelColors.size % COSTS_PALETTE.length;
                costsState.modelColors.set(modelName, COSTS_PALETTE[idx]);
            }
            return costsState.modelColors.get(modelName);
        }

        function formatPeriodLabel(period) {
            const labels = { today: 'Today', '7d': '7 days', '30d': '30 days', all: 'All time', custom: 'Custom' };
            return labels[period] || period;
        }

        function formatBreakdownLabel(breakdown) {
            const labels = { day: 'Day', week: 'Week', month: 'Month', model: 'Model', provider: 'Provider', project: 'Project', job: 'Job', kind: 'Kind' };
            return labels[breakdown] || breakdown;
        }

        function buildCostsQueryParams() {
            const params = new URLSearchParams();
            if (costsState.breakdown) params.set('group', costsState.breakdown);
            if (costsState.period === 'custom') {
                if (costsState.fromDate) params.set('from', costsState.fromDate);
                if (costsState.toDate) params.set('to', costsState.toDate);
            } else if (costsState.period === 'today') {
                const today = new Date().toISOString().split('T')[0];
                params.set('from', today);
                params.set('to', today);
            } else if (costsState.period === '7d') {
                const from = new Date();
                from.setDate(from.getDate() - 6);
                params.set('from', from.toISOString().split('T')[0]);
                params.set('to', new Date().toISOString().split('T')[0]);
            } else if (costsState.period === '30d') {
                const from = new Date();
                from.setDate(from.getDate() - 29);
                params.set('from', from.toISOString().split('T')[0]);
                params.set('to', new Date().toISOString().split('T')[0]);
            }
            // 'all' sends no date filters
            if (costsState.filter) {
                if (costsState.filter.type === 'model') params.set('model', costsState.filter.value);
                else if (costsState.filter.type === 'provider') params.set('provider', costsState.filter.value);
                else if (costsState.filter.type === 'project') params.set('project', costsState.filter.value);
                // Could add day/week/job/kind filters as needed
            }
            return params.toString();
        }

        function costsStateToUrlParams() {
            const params = new URLSearchParams();
            if (costsState.period !== '7d') params.set('period', costsState.period);
            if (costsState.breakdown !== 'day') params.set('breakdown', costsState.breakdown);
            if (costsState.period === 'custom') {
                if (costsState.fromDate) params.set('from', costsState.fromDate);
                if (costsState.toDate) params.set('to', costsState.toDate);
            }
            if (costsState.filter) {
                params.set('filter_type', costsState.filter.type);
                params.set('filter_value', costsState.filter.value);
            }
            return params.toString();
        }

        function updateUrlFromCostsState() {
            const params = costsStateToUrlParams();
            const url = params.toString() ? `#costs?${params}` : '#costs';
            if (window.location.hash !== url) {
                history.replaceState(null, '', url);
            }
        }


        async function loadRatings(showLoading = true) {
            const root = document.getElementById(ROOT_ID);
            const container = root ? root.querySelector('[data-curator-panel="ratings"]') : null;
            if (!container) return;
            if (showLoading) container.innerHTML = renderRatingsLoading();
            const request = ++ratingsRequest;
            container.setAttribute('aria-busy', 'true');
            try {
                const data = await getJson(`models/ratings?period=${encodeURIComponent(ratingsState.period)}`);
                if (request !== ratingsRequest) return;
                renderRatingsPanel(container, data);
            } catch (err) {
                if (request !== ratingsRequest) return;
                container.innerHTML = renderRatingsError(err.message || String(err));
                const retry = container.querySelector('[data-ratings-retry]');
                if (retry) retry.addEventListener('click', () => loadRatings(true));
            }
            container.removeAttribute('aria-busy');
        }

        function renderRatingsPanel(container, data) {
            ratingsState.period = ratingsPeriodValue((data && data.period) || ratingsState.period);
            container.innerHTML = renderRatingsPanelHtml(data, ratingsState);

            container.querySelectorAll('[data-ratings-period]').forEach((btn) => {
                btn.addEventListener('click', () => {
                    ratingsState.period = ratingsPeriodValue(btn.getAttribute('data-ratings-period'));
                    loadRatings(true);
                });
            });
            container.querySelectorAll('[data-ratings-fold]').forEach((btn) => {
                btn.addEventListener('click', () => {
                    ratingsState.showUnrated = !ratingsState.showUnrated;
                    renderRatingsPanel(container, data);
                });
            });
            container.querySelectorAll('[data-ratings-sort]').forEach((btn) => {
                btn.addEventListener('click', () => {
                    const column = btn.getAttribute('data-ratings-sort') || 'accuracy';
                    if (ratingsState.sortColumn === column) {
                        ratingsState.sortAsc = !ratingsState.sortAsc;
                    } else {
                        ratingsState.sortColumn = column;
                        ratingsState.sortAsc = column === 'model';
                    }
                    renderRatingsPanel(container, data);
                });
            });
            const sortSelect = container.querySelector('[data-ratings-sort-select]');
            if (sortSelect) {
                sortSelect.addEventListener('change', () => {
                    const column = sortSelect.value || 'accuracy';
                    ratingsState.sortColumn = column;
                    ratingsState.sortAsc = column === 'model';
                    renderRatingsPanel(container, data);
                });
            }
            const sortDir = container.querySelector('[data-ratings-sort-dir]');
            if (sortDir) {
                sortDir.addEventListener('click', () => {
                    ratingsState.sortAsc = !ratingsState.sortAsc;
                    renderRatingsPanel(container, data);
                });
            }
        }

        function parseCostsUrlParams() {
            const hash = window.location.hash;
            if (!hash.startsWith('#costs')) return;
            const queryStart = hash.indexOf('?');
            if (queryStart === -1) return;
            const params = new URLSearchParams(hash.slice(queryStart + 1));
            costsState.period = params.get('period') || '7d';
            costsState.breakdown = params.get('breakdown') || 'day';
            costsState.fromDate = params.get('from') || costsState.fromDate;
            costsState.toDate = params.get('to') || costsState.toDate;
            costsState.filter = params.has('filter_type') && params.has('filter_value')
                ? { type: params.get('filter_type'), value: params.get('filter_value') }
                : null;
        }

        window.addEventListener('hashchange', () => {
            if (window.location.hash.startsWith('#costs')) {
                parseCostsUrlParams();
                showSubtab('costs');
                loadCosts(true);
            } else if (window.location.hash.startsWith('#work')) {
                showSubtab('work');
                if (window.CuratorWork && typeof window.CuratorWork.show === 'function') {
                    window.CuratorWork.show(document.querySelector('[data-curator-panel="work"]'));
                }
            }
        });

        let costsRequest = 0;

        async function loadCosts(showLoading = true) {
            const root = document.getElementById(ROOT_ID);
            const container = root ? root.querySelector('[data-curator-panel="costs"]') : null;
            if (!container) return;

            if (showLoading) {
                container.innerHTML = renderCostsLoading();
            }
            const request = ++costsRequest;
            container.setAttribute('aria-busy', 'true');

            try {
                const query = buildCostsQueryParams();
                const data = await getJson(`costs?${query}`);
                // A slower answer to an earlier choice must not replace the newest one.
                if (request !== costsRequest) return;
                costsWaits = 0;
                renderCostsPanel(container, data);
            } catch (err) {
                if (request !== costsRequest) return;
                // Curator starting again takes about a minute: wait for it instead of giving up.
                if (/unreachable|timed out/.test(err.message) && costsWaits < 18) {
                    costsWaits += 1;
                    container.innerHTML = renderCostsWaiting();
                    setTimeout(() => {
                        if (request === costsRequest && container.isConnected) loadCosts(false);
                    }, 5000);
                    container.removeAttribute('aria-busy');
                    return;
                }
                costsWaits = 0;
                container.innerHTML = renderCostsError(err.message);
                container.querySelector('[data-costs-retry]').addEventListener('click', () => loadCosts(true));
            }
            container.removeAttribute('aria-busy');
        }

        function renderCostsLoading() {
            return `<div class="curator-card">
                <div class="curator-card-title">Costs</div>
                <div style="display:flex; align-items:center; justify-content:center; min-height:120px; color:#64748b;">
                    <svg class="animate-spin -ml-1 mr-3 h-8 w-8 text-sky-400" xmlns="http://www.w3.org/2000/svg" fill="none" viewBox="0 0 24 24">
                        <circle class="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" stroke-width="4"></circle>
                        <path class="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4zm2 5.291A7.962 7.962 0 014 12H0c0 3.042 1.135 5.824 3 7.938l3-2.647z"></path>
                    </svg>
                    <span>Loading cost data...</span>
                </div>
            </div>`;
        }

        let costsWaits = 0;

        function renderCostsWaiting() {
            return `<div class="curator-card" data-costs-waiting role="status">
                <div class="curator-card-title">Costs</div>
                <p class="curator-muted">Curator is starting again. The costs appear here by themselves in a moment.</p>
            </div>`;
        }

        function renderCostsError(message) {
            return `<div class="curator-card">
                <div class="curator-card-title">Costs</div>
                <div class="curator-error">The costs could not be loaded: ${escapeHtml(message)}</div>
                <div style="margin-top:0.75rem"><button type="button" class="btn btn-primary" data-costs-retry>Try again</button></div>
            </div>`;
        }

        const COSTS_ROWS_SHOWN = 12;
        const COSTS_FILTERS = ['model', 'provider', 'project'];
        const COSTS_TIMES = ['day', 'week', 'month'];

        function costsDate(iso, options) {
            const day = new Date(`${iso}T12:00:00`);
            return Number.isNaN(day.getTime()) ? iso : day.toLocaleDateString(undefined, options);
        }

        /** What a row is called: a main name and a quiet second part. */
        function costsRowName(row) {
            const group = String(row.group || '');
            switch (costsState.breakdown) {
                case 'day': return [costsDate(group, { weekday: 'short', day: 'numeric', month: 'short' }), ''];
                case 'week': return [`Week of ${costsDate(group, { day: 'numeric', month: 'short' })}`, ''];
                case 'month': return [costsDate(`${group}-01`, { month: 'long', year: 'numeric' }), ''];
                case 'model': {
                    const parts = group.split('/');
                    return [parts[parts.length - 1], parts.slice(0, -1).join('/')];
                }
                case 'job': return row.label ? [String(row.label), group] : [group, ''];
                case 'project': return group === 'unknown' ? ['No project found', ''] : [group, ''];
                default: return [group.replace(/_/g, ' '), ''];
            }
        }

        /** The first and last day of a day, week or month row. */
        function costsRowDates(group) {
            if (costsState.breakdown === 'day') return [group, group];
            const [year, month, day] = group.split('-').map(Number);
            const last = costsState.breakdown === 'week' ? new Date(year, month - 1, day + 6) : new Date(year, month, 0);
            const pad = (n) => String(n).padStart(2, '0');
            const first = costsState.breakdown === 'week' ? group : `${group}-01`;
            return [first, `${last.getFullYear()}-${pad(last.getMonth() + 1)}-${pad(last.getDate())}`];
        }

        function costsSortValue(row, column) {
            if (column === 'group') return String(row.group || '');
            if (column === 'tokens') return Number(row.tokens && row.tokens.total) || 0;
            return Number(row[column]) || 0;
        }

        function costsChange(pct, before) {
            if (pct === null || pct === undefined) return `Nothing recorded ${before}`;
            if (Number(pct) === 0) return `The same as ${before}`;
            return `${Math.abs(pct)}% ${pct > 0 ? 'more' : 'less'} than ${before}`;
        }

        function costsCoverage(coverage) {
            const parts = [];
            const count = (n) => Number(n).toLocaleString();
            if (coverage.recorded_since) parts.push(`Tokens are recorded since ${costsDate(coverage.recorded_since, { day: 'numeric', month: 'long' })}.`);
            if (coverage.attempts_without_tokens > 0) parts.push(`${count(coverage.attempts_without_tokens)} attempts have no token count.`);
            if (coverage.attempts_without_price > 0) parts.push(`${count(coverage.attempts_without_price)} runs (${formatTokens(Number(coverage.tokens_without_price) || 0)} tokens) used models nobody sells, so they have no price and count as $0.00.`);
            return parts.length ? `<p class="curator-coverage-notice">${escapeHtml(parts.join(' '))}</p>` : '';
        }

        function renderCostsPanel(container, data) {
            const overall = data.overall || {};
            const wouldHave = Number(overall.would_have_cost_usd) || 0;
            const today = overall.today || {};
            const week = overall.week || {};
            const tokens = Number(overall.tokens && overall.tokens.total) || 0;

            const options = (values, active, attr, label) => values
                .map((v) => `<button type="button" class="curator-subtab ${active === v ? 'active' : ''}" aria-pressed="${active === v}" ${attr}="${v}">${label(v)}</button>`)
                .join('');
            const kpi = (label, value, sub, cls = '') => `<div class="curator-kpi ${cls}">
                    <span class="curator-kpi-label">${label}</span>
                    <span class="curator-kpi-value">${escapeHtml(value)}</span>
                    <span class="curator-kpi-sub">${escapeHtml(sub)}</span>
                </div>`;

            const custom = costsState.period === 'custom' ? `<div class="curator-costs-dates">
                    <label>From <input type="date" data-costs-from value="${escapeHtml(costsState.fromDate || '')}"></label>
                    <label>To <input type="date" data-costs-to value="${escapeHtml(costsState.toDate || '')}"></label>
                </div>` : '';
            const chip = costsState.filter ? `<div class="curator-filter-chip">
                    <span>Only ${escapeHtml(costsState.filter.type)} <strong>${escapeHtml(costsState.filter.value)}</strong></span>
                    <button type="button" data-costs-clear-filter aria-label="Show everything again">✕</button>
                </div>` : '';

            let rows = [...(data.rows || [])];
            if (costsState.sortColumn) {
                const direction = costsState.sortAsc ? 1 : -1;
                rows.sort((a, b) => {
                    const x = costsSortValue(a, costsState.sortColumn);
                    const y = costsSortValue(b, costsState.sortColumn);
                    return (x < y ? -1 : x > y ? 1 : 0) * direction;
                });
            } else if (COSTS_TIMES.includes(costsState.breakdown)) {
                rows.reverse();  // the newest day first
            }
            const total = rows.length;
            const hidden = costsState.showAll ? 0 : Math.max(0, total - COSTS_ROWS_SHOWN);
            if (hidden) rows = rows.slice(0, COSTS_ROWS_SHOWN);

            const drills = COSTS_FILTERS.includes(costsState.breakdown) || COSTS_TIMES.includes(costsState.breakdown);
            const body = rows.map((row) => {
                const [name, detail] = costsRowName(row);
                const would = Number(row.would_have_cost_usd) || 0;
                const share = wouldHave > 0 ? (would / wouldHave) * 100 : 0;
                const label = `<span class="curator-costs-name">${escapeHtml(name)}</span>${detail ? `<span class="curator-costs-detail">${escapeHtml(detail)}</span>` : ''}`;
                return `<tr>
                    <td class="curator-costs-who">${drills
                        ? `<button type="button" data-costs-drill="${escapeHtml(String(row.group || ''))}">${label}</button>`
                        : label}</td>
                    <td class="curator-costs-num curator-costs-main" data-label="Would have cost">${escapeHtml(formatUsd(would))}</td>
                    <td class="curator-costs-num" data-label="Paid">${escapeHtml(formatUsd(row.paid_usd))}</td>
                    <td class="curator-costs-num" data-label="Tokens">${escapeHtml(formatTokens(row.tokens && row.tokens.total))}</td>
                    <td class="curator-costs-num" data-label="Jobs">${Number(row.jobs) || 0}</td>
                    <td class="curator-costs-share"><span class="curator-share-bar" aria-hidden="true"><span style="width:${share.toFixed(1)}%"></span></span><span>${share > 0 && share < 0.1 ? '&lt;0.1' : share.toFixed(1)}%</span></td>
                </tr>`;
            }).join('');
            const heading = (column, text, cls = '') => {
                const active = costsState.sortColumn === column;
                const state = active ? (costsState.sortAsc ? 'ascending' : 'descending') : 'none';
                return `<th class="${cls}" aria-sort="${state}"><button type="button" data-sort="${column}">${text}${active ? (costsState.sortAsc ? ' ▲' : ' ▼') : ''}</button></th>`;
            };

            container.innerHTML = `
                <div class="curator-card curator-costs">
                    <div class="curator-costs-head">
                        <div class="curator-card-title">Costs</div>
                        <a href="${escapeHtml(`/api/curator/costs.csv?${buildCostsQueryParams()}`)}" class="btn btn-secondary btn-sm" download="costs.csv">Download CSV</a>
                    </div>
                    <div class="curator-subtabs" role="group" aria-label="Period">${options(['today', '7d', '30d', 'all', 'custom'], costsState.period, 'data-costs-period', formatPeriodLabel)}</div>
                    ${custom}${chip}
                    <div class="curator-kpi-grid curator-costs-kpis">
                        ${kpi('Saved', formatUsd(overall.saved_usd || 0), 'by using free models', 'curator-kpi-teal')}
                        ${kpi('Would have cost', formatUsd(wouldHave), 'at normal prices')}
                        ${kpi('Paid', formatUsd(overall.paid_usd || 0), 'real money spent', 'curator-kpi-green')}
                        ${kpi('Tokens', formatTokens(tokens), `${(overall.attempts || 0).toLocaleString()} attempts, ${(overall.jobs || 0).toLocaleString()} jobs`)}
                        ${kpi('Saved today', formatUsd((today.would_have_cost_usd || 0) - (today.paid_usd || 0)), costsChange(today.would_change_pct, 'by this time yesterday'))}
                        ${kpi('Saved this week', formatUsd((week.would_have_cost_usd || 0) - (week.paid_usd || 0)), costsChange(week.would_change_pct, 'by this time last week'))}
                    </div>
                    <div class="curator-costs-chart">
                        <div class="curator-card-title">What each day would have cost, by model</div>
                        ${(data.series || []).length
                            ? '<div class="curator-costs-canvas"><canvas id="curator-costs-chart" role="img" aria-label="Cost per day, stacked by model. The table below has the same numbers."></canvas></div>'
                            : '<p class="curator-muted">Nothing was recorded in this period.</p>'}
                    </div>
                    <div class="curator-subtabs" role="group" aria-label="Break down by">${options(['day', 'week', 'month', 'model', 'provider', 'project', 'job', 'kind'], costsState.breakdown, 'data-costs-breakdown', formatBreakdownLabel)}</div>
                    ${total ? `<div class="curator-table-wrap"><table class="curator-table">
                        <thead><tr>${heading('group', formatBreakdownLabel(costsState.breakdown))}${heading('would_have_cost_usd', 'Would have cost', 'curator-costs-num')}${heading('paid_usd', 'Paid', 'curator-costs-num')}${heading('tokens', 'Tokens', 'curator-costs-num')}${heading('jobs', 'Jobs', 'curator-costs-num')}<th>Share</th></tr></thead>
                        <tbody>${body}</tbody>
                    </table></div>` : ''}
                    ${hidden ? `<button type="button" class="btn btn-secondary curator-costs-more" data-costs-more>Show all ${total}</button>` : ''}
                    ${costsCoverage(data.coverage || {})}
                </div>`;

            renderCostsChart(data.series || []);  // needs the canvas made above

            const reload = () => { costsState.showAll = false; updateUrlFromCostsState(); loadCosts(false); };
            const on = (selector, type, handler) => container.querySelectorAll(selector)
                .forEach((el) => el.addEventListener(type, () => handler(el)));
            on('[data-costs-period]', 'click', (el) => {
                costsState.period = el.getAttribute('data-costs-period');
                if (costsState.period !== 'custom') {
                    costsState.fromDate = null;
                    costsState.toDate = null;
                }
                reload();
            });
            on('[data-costs-from]', 'change', (el) => { costsState.fromDate = el.value || null; reload(); });
            on('[data-costs-to]', 'change', (el) => { costsState.toDate = el.value || null; reload(); });
            on('[data-costs-breakdown]', 'click', (el) => {
                costsState.breakdown = el.getAttribute('data-costs-breakdown');
                costsState.sortColumn = null;
                reload();
            });
            on('[data-costs-clear-filter]', 'click', () => { costsState.filter = null; reload(); });
            on('[data-costs-more]', 'click', () => { costsState.showAll = true; renderCostsPanel(container, data); });
            on('[data-costs-drill]', 'click', (el) => {
                const value = el.getAttribute('data-costs-drill');
                if (COSTS_TIMES.includes(costsState.breakdown)) {
                    [costsState.fromDate, costsState.toDate] = costsRowDates(value);
                    costsState.period = 'custom';
                    costsState.breakdown = 'model';
                } else {
                    costsState.filter = { type: costsState.breakdown, value };
                    costsState.breakdown = 'day';
                }
                costsState.sortColumn = null;
                reload();
            });
            on('[data-sort]', 'click', (el) => {
                const column = el.getAttribute('data-sort');
                costsState.sortAsc = costsState.sortColumn === column ? !costsState.sortAsc : column === 'group';
                costsState.sortColumn = column;
                renderCostsPanel(container, data);
            });
        }

        function renderCostsChart(series) {
            const ctx = document.getElementById('curator-costs-chart');
            if (!ctx) return;
            if (costsChart) {
                costsChart.destroy();
                costsChart = null;
            }

            if (!series.length) {
                ctx.getContext('2d').clearRect(0, 0, ctx.width, ctx.height);
                return;
            }

            // Get all model names from series
            const modelNames = new Set();
            series.forEach((day) => {
                Object.keys(day).forEach((k) => { if (k !== 'date' && k !== 'Other') modelNames.add(k); });
            });
            const sortedModels = Array.from(modelNames).sort((a, b) => {
                const totalA = series.reduce((sum, d) => sum + (d[a] || 0), 0);
                const totalB = series.reduce((sum, d) => sum + (d[b] || 0), 0);
                return totalB - totalA;
            });
            // Top 6 + Other
            const topModels = sortedModels.slice(0, 6);
            const otherModels = sortedModels.slice(6);

            const labels = series.map((d) => costsDate(d.date, { day: 'numeric', month: 'short' }));
            const datasets = topModels.map((model, idx) => ({
                label: model.split('/').pop(),
                data: series.map((d) => d[model] || 0),
                backgroundColor: getModelColor(model),
                maxBarThickness: 64,
            }));
            if (otherModels.length || series.some((d) => d.Other)) {
                datasets.push({
                    label: 'Other',
                    data: series.map((d) => otherModels.reduce((sum, m) => sum + (d[m] || 0), d.Other || 0)),
                    backgroundColor: '#64748b',
                    maxBarThickness: 64,
                });
            }

            costsChart = new Chart(ctx, {
                type: 'bar',
                data: { labels, datasets },
                options: {
                    responsive: true,
                    maintainAspectRatio: false,
                    interaction: { mode: 'index', intersect: false },
                    plugins: {
                        legend: { display: true, position: 'bottom', labels: { color: '#cbd5e1', font: { size: 11 }, usePointStyle: true, boxHeight: 7, padding: 12 } },
                        tooltip: {
                            mode: 'index',
                            intersect: false,
                            callbacks: {
                                label: (ctx) => `${ctx.dataset.label}: ${formatUsd(ctx.parsed.y)}`,
                                labelTextColor: () => '#f8fafc',
                                footerTextColor: () => '#94a3b8',
                            },
                        },
                    },
                    scales: {
                        x: { stacked: true, grid: { display: false }, ticks: { color: '#94a3b8', maxRotation: 0, autoSkip: true, font: { size: 10 } } },
                        y: { stacked: true, beginAtZero: true, grid: { color: 'rgba(148,163,184,0.1)' }, ticks: { color: '#94a3b8', font: { size: 10 }, callback: (val) => (val >= 10 || val === 0 ? `$${Math.round(val).toLocaleString()}` : formatUsd(val)) } },
                    },
                },
            });
        }

        function updateElapsed() {
            document.querySelectorAll('.curator-elapsed[data-started-at]').forEach((el) => {
                const startedAt = el.getAttribute('data-started-at') || '';
                el.textContent = elapsedText(startedAt);
            });
        }

        function stopTick() {
            if (tickTimer) {
                clearInterval(tickTimer);
                tickTimer = null;
            }
        }

        function ensureTick() {
            if (!tickTimer) {
                tickTimer = setInterval(updateElapsed, 1000);
            }
        }

        function stopPolling() {
            if (pollTimer) {
                clearTimeout(pollTimer);
                pollTimer = null;
            }
            setLiveDot(false);
        }

        function schedulePoll() {
            stopPolling();
            const delay = nextPollDelay(activeTab, document.visibilityState === 'visible');
            if (delay == null) return;
            setLiveDot(true);
            pollTimer = setTimeout(async () => {
                pollTimer = null;
                await load(false);
                schedulePoll();
            }, delay);
        }

        function clearPendingCancel(jobId) {
            const entry = pendingCancels.get(jobId);
            if (entry && entry.timer) clearTimeout(entry.timer);
            pendingCancels.delete(jobId);
        }

        function armCancel(jobId, button) {
            clearPendingCancel(jobId);
            if (button) {
                button.textContent = 'Confirm cancel';
                button.classList.add('curator-cancel-confirm');
            }
            const timer = setTimeout(() => {
                pendingCancels.delete(jobId);
                const btn = document.querySelector(`[data-cancel-job="${CSS.escape(jobId)}"]`);
                if (btn) {
                    btn.textContent = 'Cancel';
                    btn.classList.remove('curator-cancel-confirm');
                }
            }, 5000);
            pendingCancels.set(jobId, { timer });
        }

        async function doCancel(jobId) {
            clearPendingCancel(jobId);
            let failure = '';
            try {
                await getJson(`jobs/${encodeURIComponent(jobId)}/cancel`, {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: '{}',
                });
            } catch (err) {
                failure = `Cancel failed: ${err.message}`;
            }
            await load(true);
            if (failure) setStatus(failure);
        }

        // "Fix it, keep the work": one action makes the follow-up job that
        // goes on in the rejected job's worktree with its reason. Twice gives
        // one job; the API says so and the status repeats it.
        async function doContinue(jobId) {
            let failure = '';
            let status = '';
            try {
                const res = await getJson(`jobs/${encodeURIComponent(jobId)}/continue`, {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: '{}',
                });
                if (res && res.existing) {
                    status = `Job ${res.job_id} already continues this work.`;
                } else if (res && res.job_id) {
                    status = `Follow-up job ${res.job_id} queued with the reason and the work kept.`;
                }
            } catch (err) {
                failure = `Continue failed: ${err.message}`;
            }
            await load(true);
            if (failure) setStatus(failure);
            else if (status) setStatus(status);
        }

        // Jump to another job's row in the recent list (the follow-up link of
        // a rejection). When the job is not in the loaded list, say so.
        function jumpToJob(jobId) {
            if (!jobId) return;
            const row = document.querySelector(`[data-job="${CSS.escape(jobId)}"]`);
            if (row && typeof row.scrollIntoView === 'function') {
                row.scrollIntoView({ block: 'center' });
                row.classList.add('curator-job-flash');
                setTimeout(() => row.classList.remove('curator-job-flash'), 2000);
            } else {
                setStatus(`Job ${jobId} is not in the recent list.`);
            }
        }

        async function doReview(jobId, decision) {
            const noteInput = document.querySelector(`[data-review-note="${CSS.escape(jobId)}"]`);
            const note = noteInput ? noteInput.value : '';
            try {
                await getJson(`jobs/${encodeURIComponent(jobId)}/review`, {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ decision, note }),
                });
                errorMessage = '';
                setStatus('Review recorded.');
            } catch (err) {
                setStatus(`Review failed: ${err.message}`);
            }
            await load(true);
        }

        async function doAIReview(jobId) {
            try {
                const res = await getJson(`jobs/${encodeURIComponent(jobId)}/ai-review`, {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: '{}',
                });
                errorMessage = '';
                const status = res && res.status;
                if (status === 'approved') setStatus('AI review approved.');
                else if (status === 'fixup_queued') {
                    const n = res && res.issues ? res.issues.length : 0;
                    setStatus(`AI found ${n} issue(s); fixup queued.`);
                } else if (status === 'issues_noted') setStatus('AI found issues; no fixup queued.');
                else if (status === 'reviewer_failed') {
                    const tried = (res && res.tried) || [];
                    setStatus(`AI review failed after ${tried.length} candidate(s) tried.`);
                } else if (status === 'no_diff_available') setStatus('No diff available to review.');
                else if (status === 'no_reviewer_available') setStatus('No reviewer available right now.');
                else if (status === 'no_verified_commit') setStatus('No verified commit to review.');
                else setStatus(`AI review complete: ${String(status || 'done')}.`);
            } catch (err) {
                setStatus(`AI review failed: ${err.message}`);
            } finally {
                await load(true);
            }
        }

        async function doSyncPushed() {
            try {
                const data = await getJson('jobs/reconcile-pushed', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({}),
                });
                const reconciled = Number(data && data.reconciled) || 0;
                const checked = Number(data && data.checked) || 0;
                setStatus(`Synced pushed: ${reconciled}/${checked} jobs reconciled.`);
            } catch (err) {
                setStatus(`Sync pushed failed: ${err.message}`);
            } finally {
                await load(true);
            }
        }

        async function doProbeRoute(routeId) {
            if (probingRoutes.has(routeId)) return;
            probingRoutes.add(routeId);
            const button = document.querySelector(`[data-probe-route="${CSS.escape(routeId)}"]`);
            if (button) {
                button.disabled = true;
                button.textContent = 'Probing...';
            }
            try {
                await getJson(`routes/${encodeURIComponent(routeId)}/probe`, {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ tier: 'tool_call' }),
                });
                setStatus(`Probed ${routeId}.`);
            } catch (err) {
                setStatus(`Probe failed: ${err.message}`);
            } finally {
                probingRoutes.delete(routeId);
            }
            await load(false);
        }

        async function doProbeSweep() {
            if (sweepRunning) return;
            const button = document.getElementById('curator-probe-routes');
            sweepRunning = true;
            if (button) button.disabled = true;
            setStatus('Probing free routes...');
            try {
                const data = await getJson('probes/run', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ limit: 10, free_only: true }),
                });
                const probed = Number(data && data.probed) || 0;
                const skipped = Number(data && data.skipped) || 0;
                setStatus(`Probe sweep: ${probed} probed, ${skipped} waiting.`);
            } catch (err) {
                setStatus(`Probe sweep failed: ${err.message}`);
            } finally {
                sweepRunning = false;
                if (button) button.disabled = false;
            }
            await load(false);
        }

        function capturePreviewForm() {
            const kindInput = document.getElementById('curator-preview-kind');
            const laneInput = document.getElementById('curator-preview-lane');
            const privacyInput = document.getElementById('curator-preview-privacy');
            const visionInput = document.getElementById('curator-preview-vision');
            const smallFixInput = document.getElementById('curator-preview-smallfix');
            previewForm = {
                kind: kindInput ? kindInput.value : previewForm.kind,
                lane: laneInput ? laneInput.value : previewForm.lane,
                privacy: privacyInput ? privacyInput.value : previewForm.privacy,
                needs_vision: !!(visionInput && visionInput.checked),
                small_fix: !!(smallFixInput && smallFixInput.checked),
            };
        }

        // Write the preview results into the live container. A poll can replace
        // the root mid-request, so the container is looked up again rather than
        // kept: writing into a detached node would show a stale "Ranking..." row.
        function setPreviewResults(html) {
            previewResultsHtml = html;
            const container = document.getElementById('curator-preview-results');
            if (container) container.innerHTML = html;
        }

        async function doPreview() {
            capturePreviewForm();
            // A run keeps the drawer open, so a poll re-render cannot swallow
            // the results the person just asked for.
            previewOpen = true;
            setPreviewResults('<div class="curator-muted">Ranking routes...</div>');
            try {
                const data = await getJson('curate', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify(curateBody(previewForm)),
                });
                const container = document.getElementById('curator-preview-results');
                if (container) {
                    renderPreviewResults(data, container);
                    previewResultsHtml = container.innerHTML;
                }
            } catch (err) {
                setPreviewResults(`<div class="curator-error">${escapeHtml(err.message)}</div>`);
            }
        }

        function onHeartbeatToggleChange() {
            eventCursors.clear();
            eventsHtml.clear();
            if (!lastPayload) return;
            for (const jobId of Array.from(openJobs)) {
                const box = document.getElementById(`curator-events-${jobId}`);
                if (box) renderJobDetail(jobId, box);
            }
        }

        // Delegated on the root element, which survives every innerHTML
        // re-render. Detail panels (review buttons, probe buttons) are created
        // after a render, so a per-render listener would miss them.
        function renderQueuedPopoverContent(container, job) {
            clearChildren(container);
            if (!job) return;
            const reason = job.queued_reason || job.wait_reason || 'Queued';
            const code = job.queued_reason_code || 'queued';
            const top = document.createElement('div');
            top.className = 'curator-queued-popover-top';
            appendPill(top, queuedReasonCategory(code), 'curator-queued');
            if (job.queue_position !== null && job.queue_position !== undefined) {
                appendText(top, 'span', `Queue position: ${job.queue_position}`, 'curator-muted');
            }
            container.appendChild(top);
            appendText(container, 'div', String(reason), 'curator-note');
            const blockingTitle = job.queued_blocking_title;
            const blockingId = job.queued_blocking_job_id;
            if (blockingTitle || blockingId) {
                const line = document.createElement('div');
                line.className = 'curator-muted';
                line.textContent = `Blocking job: ${blockingTitle || ''}${blockingTitle && blockingId ? ' ' : ''}${blockingId ? `(${blockingId})` : ''}`.trim();
                container.appendChild(line);
            }
            const details = job.queued_details;
            if (details && typeof details === 'object' && Object.keys(details).length) {
                const pre = document.createElement('pre');
                pre.className = 'curator-note curator-queued-details';
                pre.textContent = JSON.stringify(details, null, 2);
                container.appendChild(pre);
            }
        }

        function renderQueuedSummaryPopoverContent(container) {
            clearChildren(container);
            const jobs = ((lastPayload && lastPayload.jobs && lastPayload.jobs.jobs) || []).filter((job) => isQueuedState(job && job.state));
            if (!jobs.length) {
                appendText(container, 'div', 'No queued jobs.', 'curator-muted');
                return;
            }
            jobs.forEach((job) => {
                const row = document.createElement('div');
                row.className = 'curator-queued-summary-row';
                const title = (job.title || '').trim() || job.id || 'Queued job';
                appendText(row, 'div', title, 'curator-job-title');
                const meta = document.createElement('div');
                meta.className = 'curator-now-meta';
                appendPill(meta, queuedReasonCategory(job.queued_reason_code || 'queued'), 'curator-queued');
                if (job.queue_position !== null && job.queue_position !== undefined) {
                    appendText(meta, 'span', `#${job.queue_position}`, 'curator-muted');
                }
                const reason = job.queued_reason || job.wait_reason || '';
                if (reason) appendText(meta, 'span', String(reason), 'curator-muted');
                row.appendChild(meta);
                container.appendChild(row);
            });
        }

        function toggleQueuedSummaryPopover(button) {
            const popover = document.getElementById('curator-queued-summary-popover');
            if (!popover) return;
            const willOpen = popover.classList.contains('d-none');
            popover.classList.toggle('d-none', !willOpen);
            if (button) button.setAttribute('aria-expanded', willOpen ? 'true' : 'false');
            if (willOpen) renderQueuedSummaryPopoverContent(popover);
        }

        function toggleQueuedJobPopover(jobId, button) {
            const popover = document.getElementById(`curator-queued-popover-${jobId}`);
            if (!popover) return;
            const willOpen = popover.classList.contains('d-none');
            // close other queued job popovers
            document.querySelectorAll('.curator-queued-popover[data-queued-popover]').forEach((el) => {
                if (el.id !== `curator-queued-popover-${jobId}`) {
                    el.classList.add('d-none');
                }
            });
            document.querySelectorAll('.curator-queued-btn[data-queued-job]').forEach((el) => {
                if (el.getAttribute('data-queued-job') !== jobId) el.setAttribute('aria-expanded', 'false');
            });
            popover.classList.toggle('d-none', !willOpen);
            if (button) button.setAttribute('aria-expanded', willOpen ? 'true' : 'false');
            if (willOpen) {
                const job = findJob(jobId);
                renderQueuedPopoverContent(popover, job);
            }
        }

        async function onRootClick(event) {
            const target = event.target instanceof Element ? event.target : null;
            if (!target) return;
            const subtabBtn = target.closest('[data-curator-subtab]');
            if (subtabBtn) {
                event.preventDefault();
                showSubtab(subtabBtn.getAttribute('data-curator-subtab') || 'jobs');
                if (activeSubtab === 'lessons') window.CuratorLessons.load(document.querySelector('[data-curator-panel="lessons"]'));
                if (activeSubtab === 'work') {
                    if (window.CuratorWork && typeof window.CuratorWork.show === 'function') {
                        window.CuratorWork.show(document.querySelector('[data-curator-panel="work"]'));
                    }
                } else if (window.location.hash.startsWith('#work')) {
                    history.replaceState(null, '', '#curator');
                }
                if (activeSubtab === 'costs') {
                    updateUrlFromCostsState();
                    loadCosts(true);
                } else if (window.location.hash.startsWith('#costs')) {
                    history.replaceState(null, '', '#curator');
                }
                if (activeSubtab === 'ratings') {
                    loadRatings(true);
                }
                return;
            }
            const inspectorClose = target.closest('#curator-inspector-close');
            if (inspectorClose) {
                event.preventDefault();
                closeModelInspector();
                return;
            }
            const modelLink = target.closest('.curator-model-link[data-model-id]');
            if (modelLink) {
                event.preventDefault();
                event.stopPropagation();
                const modelId = modelLink.getAttribute('data-model-id');
                if (modelId) await openModelInspector(modelId);
                return;
            }
            const queuedSummaryBtn = target.closest('.curator-queued-summary-btn');
            if (queuedSummaryBtn) {
                event.preventDefault();
                event.stopPropagation();
                toggleQueuedSummaryPopover(queuedSummaryBtn);
                return;
            }
            const queuedBtn = target.closest('.curator-queued-btn[data-queued-job]');
            if (queuedBtn) {
                event.preventDefault();
                event.stopPropagation();
                const jobId = queuedBtn.getAttribute('data-queued-job');
                if (jobId) toggleQueuedJobPopover(jobId, queuedBtn);
                return;
            }
            const reviewBtn = target.closest('[data-review-decision]');
            if (reviewBtn) {
                event.preventDefault();
                event.stopPropagation();
                const jobId = reviewBtn.getAttribute('data-review-job');
                const decision = reviewBtn.getAttribute('data-review-decision');
                if (!jobId || !decision) return;
                reviewBtn.disabled = true;
                await doReview(jobId, decision);
                return;
            }
            const aiReviewBtn = target.closest('[data-ai-review-job]');
            if (aiReviewBtn) {
                event.preventDefault();
                event.stopPropagation();
                const jobId = aiReviewBtn.getAttribute('data-ai-review-job');
                if (!jobId) return;
                aiReviewBtn.disabled = true;
                await doAIReview(jobId);
                return;
            }
            const probeBtn = target.closest('[data-probe-route]');
            if (probeBtn) {
                event.preventDefault();
                event.stopPropagation();
                const routeId = probeBtn.getAttribute('data-probe-route');
                if (!routeId) return;
                await doProbeRoute(routeId);
                return;
            }
            const cancelBtn = target.closest('[data-cancel-job]');
            if (cancelBtn) {
                event.preventDefault();
                event.stopPropagation();
                const jobId = cancelBtn.getAttribute('data-cancel-job');
                if (!jobId) return;
                if (pendingCancels.has(jobId)) {
                    cancelBtn.disabled = true;
                    await doCancel(jobId);
                    return;
                }
                armCancel(jobId, cancelBtn);
                return;
            }
            const continueBtn = target.closest('[data-continue-job]');
            if (continueBtn) {
                event.preventDefault();
                event.stopPropagation();
                const jobId = continueBtn.getAttribute('data-continue-job');
                if (!jobId) return;
                continueBtn.disabled = true;
                await doContinue(jobId);
                return;
            }
            const jobLink = target.closest('[data-job-link]');
            if (jobLink) {
                event.preventDefault();
                event.stopPropagation();
                jumpToJob(jobLink.getAttribute('data-job-link'));
                return;
            }
            const previewRun = target.closest('#curator-preview-run');
            if (previewRun) {
                event.preventDefault();
                doPreview();
                return;
            }
            const jobBtn = target.closest('.curator-job');
            if (jobBtn && jobBtn.dataset.job) {
                toggleJob(jobBtn.dataset.job);
                return;
            }
            const nowBtn = target.closest('.curator-now-toggle');
            if (nowBtn && nowBtn.dataset.job) {
                toggleJob(nowBtn.dataset.job);
            }
        }

        function onRootChange(event) {
            const target = event.target;
            if (!(target instanceof Element)) return;
            if (target.closest('#curator-preview-kind, #curator-preview-lane, #curator-preview-privacy, #curator-preview-vision, #curator-preview-smallfix')) {
                capturePreviewForm();
            }
        }

        function bindRootEvents() {
            const root = document.getElementById(ROOT_ID);
            if (!root || root.dataset.curatorBound === '1') return;
            root.dataset.curatorBound = '1';
            root.addEventListener('click', onRootClick);
            root.addEventListener('change', onRootChange);
        }

        async function load(manual) {
            const root = document.getElementById(ROOT_ID);
            if (!root || loading) return;
            loading = true;
            if (manual) setStatus('Loading...');
            try {
                // The jobs are what the page is opened for: draw them as soon as they are
                // here, the lists of the other tabs follow.
                const healthAnswer = getJson('health');
                const jobsAnswer = getJson('jobs?limit=60');
                if (!lastPayload) {
                    Promise.all([healthAnswer, jobsAnswer]).then(([health, jobs]) => {
                        if (lastPayload) return;
                        drawAll(root, { health, jobs, firstLook: true });
                        bindRootEvents();
                        ensureTick();
                    }).catch(() => {});  // told below, with the other answers
                }
                const [health, routes, jobs, trackRecord, providerStatus, pricingSummary, costs, providerOverview] = await Promise.all([
                    healthAnswer,
                    getJson('route-health'),
                    jobsAnswer,
                    getJson('track-record'),
                    getJson('provider-status').catch(() => ({ count: 0, providers: [] })),
                    getJson('pricing').catch(() => ({ count: 0, models: [] })),
                    getJson('costs').catch(() => null),
                    getJson('provider-overview').catch(() => ({ providers: [] })),
                ]);
                errorMessage = '';
                lastPayload = { health, routes, jobs, trackRecord, providerStatus, pricingSummary, costs, providerOverview };
                const details = root.querySelector('details.curator-details:not(.curator-preview)');
                if (details) routesOpen = details.open;
                const preview = root.querySelector('details.curator-preview');
                if (preview) previewOpen = preview.open;
                drawAll(root, lastPayload);
                bindRootEvents();
                await restoreOpenJobs();
                renderInspectorBody();
                updateReviewBadge(health);
                setStatus(`Updated ${new Date().toLocaleTimeString()}`);
                ensureTick();
                // Load review queue asynchronously
                loadAndRenderReviewQueue();
            } catch (err) {
                errorMessage = err.message;
                if (lastPayload) {
                    drawAll(root, lastPayload);
                    bindRootEvents();
                    await restoreOpenJobs();
                    renderInspectorBody();
                } else {
                    root.innerHTML = `<div class="curator-card"><div class="curator-error">Curator unavailable: ${escapeHtml(err.message)}</div></div>`;
                }
                setStatus('');
            } finally {
                loading = false;
            }
        }

        async function refreshCatalog() {
            const btn = document.getElementById('curator-refresh-catalog');
            if (btn) btn.disabled = true;
            setStatus('Refreshing catalog (can take a minute)...');
            try {
                const report = await getJson('catalog/refresh', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: '{}',
                });
                setStatus(`Catalog: ${report.routes} routes (${report.inserted} new, ${report.updated} updated)`);
                await load(false);
            } catch (err) {
                setStatus(`Refresh failed: ${err.message}`);
            } finally {
                if (btn) btn.disabled = false;
            }
        }

        document.addEventListener('DOMContentLoaded', () => {
            bindRootEvents();
            const reload = document.getElementById('curator-reload');
            if (reload) reload.addEventListener('click', () => load(true));
            const refresh = document.getElementById('curator-refresh-catalog');
            if (refresh) refresh.addEventListener('click', refreshCatalog);
            const syncPushed = document.getElementById('curator-sync-pushed');
            if (syncPushed) syncPushed.addEventListener('click', doSyncPushed);
            const probe = document.getElementById('curator-probe-routes');
            if (probe) probe.addEventListener('click', doProbeSweep);
            const heartbeats = document.getElementById('curator-show-heartbeats');
            if (heartbeats) heartbeats.addEventListener('change', onHeartbeatToggleChange);
            document.addEventListener('keydown', (event) => {
                if (event.key === 'Escape' && inspectorModelId) {
                    closeModelInspector();
                }
            });
        });

        document.addEventListener('tabChanged', (event) => {
            activeTab = event.detail || '';
            if (activeTab === 'curator') {
                if (window.location.hash.startsWith('#costs')) {
                    parseCostsUrlParams();
                    showSubtab('costs');
                } else if (window.location.hash.startsWith('#work')) {
                    showSubtab('work');
                }
                load(true);
                schedulePoll();
            } else {
                stopPolling();
                stopTick();
            }
        });

        document.addEventListener('visibilitychange', () => {
            if (document.visibilityState === 'visible') {
                if (activeTab === 'curator') {
                    load(false);
                    schedulePoll();
                }
            } else {
                stopPolling();
            }
        });

        window.alpacaCurator = { load };
    }());
}
}());
