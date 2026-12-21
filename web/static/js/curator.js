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
    return 'Not reviewed';
}

function qualityByModel(jobs) {
    const out = {};
    (jobs || []).forEach((job) => {
        const key = shortModel(job && job.model);
        if (!out[key]) out[key] = { accepted: 0, with_fixes: 0, rejected: 0, unreviewed: 0 };
        const decision = job && job.review && job.review.decision;
        if (decision === 'accepted') out[key].accepted += 1;
        else if (decision === 'accepted_with_fixes') out[key].with_fixes += 1;
        else if (decision === 'rejected') out[key].rejected += 1;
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
    const started = job.started_at || '';
    const elapsed = escapeHtml(elapsedText(started, nowMs));
    const attempts = Number(job.attempts) || 0;
    const commits = Number(job.commits) || 0;
    const subject = escapeHtml(commitSubject(job));
    const pending = !!opts.cancelPending;
    const cancelLabel = pending ? 'Confirm cancel' : 'Cancel';
    const cancelClass = pending ? 'curator-cancel-confirm' : '';
    const worktree = worktreeName(job.worktree);
    const lanePriority = lanePriorityLabel(job);
    const wait = isQueuedState(job.state) && job.wait_reason ? escapeHtml(String(job.wait_reason)) : '';
    const meta = [
        providerBadge(job),
        `<span class="curator-model" title="${escapeHtml(fullModel)}">${model}</span>`,
        job.harness ? `<span class="curator-muted">harness ${escapeHtml(String(job.harness))}</span>` : '',
        job.kind ? `<span class="curator-muted">${escapeHtml(String(job.kind))}</span>` : '',
        lanePriority ? `<span class="curator-muted">${escapeHtml(lanePriority)}</span>` : '',
        worktree ? `<span class="curator-muted curator-worktree" title="${escapeHtml(String(job.worktree || ''))}">${escapeHtml(worktree)}</span>` : '',
        `<span class="curator-pill ${jobStateClass(job.state)}">${escapeHtml(jobStateLabel(job.state))}</span>`,
        `<span class="curator-muted">elapsed <span class="curator-elapsed" data-started-at="${escapeHtml(started)}">${elapsed}</span></span>`,
        `<span class="curator-muted">attempts ${attempts}</span>`,
        commits > 0 ? `<span class="curator-pill curator-ok">commits ${commits}</span>` : '',
        wait ? `<span class="curator-pill curator-queued" title="waiting to start">${wait}</span>` : '',
    ].filter(Boolean).join(' ');
    return `<div class="curator-now-item" data-job="${id}">
        <button type="button" class="curator-now-main curator-now-toggle" data-job="${id}" title="${escapeHtml(fullModel)}">
            <span class="curator-now-title">${title}</span>
            <span class="curator-now-meta">${meta}</span>
            ${subject ? `<span class="curator-muted curator-now-commit">last commit: ${subject}</span>` : ''}
        </button>
        <div class="curator-now-actions">
            <button type="button" class="btn btn-secondary curator-cancel-btn ${cancelClass}" data-cancel-job="${id}">${cancelLabel}</button>
        </div>
    </div>
    <div class="curator-events d-none" id="curator-events-${id}"></div>`;
}

// One Recent jobs row: state pill, title, provider badge beside the model,
// harness, worktree basename, duration, attempts, commits, fix-ups and review
// pills, plus the hidden events box the toggle fills.
function renderRecentItem(job) {
    const id = escapeHtml(job.id || '');
    const title = escapeHtml((job.title || '').trim() || job.id || '');
    const fullModel = job.model != null ? String(job.model) : '';
    const model = escapeHtml(shortModel(job.model) || fullModel);
    const runTime = job.run_seconds == null ? '-' : formatDuration(job.run_seconds);
    const attempts = Number(job.attempts) || 0;
    const commits = Number(job.commits) || 0;
    const worktree = worktreeName(job.worktree);
    const fixups = Array.isArray(job.fixups) ? job.fixups : [];
    const fixupPill = fixups.length > 0 ? `<span class="curator-pill curator-fixup">Fix-ups ${fixups.length}</span>` : '';
    const review = reviewLabel(job.review);
    const needsReview = job.state === 'awaiting_review' && !job.review;
    const reviewPill = needsReview ? '<span class="curator-pill curator-throttled">Needs review</span>' : '';
    return `<button type="button" class="curator-job" data-job="${id}" title="${escapeHtml(fullModel)}">
            <span class="curator-job-line1">
                <span class="curator-pill ${jobStateClass(job.state)}">${escapeHtml(jobStateLabel(job.state))}</span>
                <span class="curator-job-title">${title}</span>
            </span>
            <span class="curator-job-line2">
                ${providerBadge(job)}
                <span class="curator-muted curator-model">${model}</span>
                ${job.harness ? `<span class="curator-muted">harness ${escapeHtml(String(job.harness))}</span>` : ''}
                ${worktree ? `<span class="curator-muted curator-worktree" title="${escapeHtml(String(job.worktree || ''))}">${escapeHtml(worktree)}</span>` : ''}
                <span class="curator-muted">${escapeHtml(runTime)}</span>
                <span class="curator-muted">attempts ${attempts}</span>
                ${commits > 0 ? `<span class="curator-pill curator-ok">commits ${commits}</span>` : ''}
                ${fixupPill}
                ${reviewPill}
                <span class="curator-pill ${reviewPillClass(review)}">${escapeHtml(review)}</span>
            </span>
        </button>
        <div class="curator-events d-none" id="curator-events-${id}"></div>`;
}

// The Now header strip: running count per provider, the queued count, and the
// awaiting-review count. Empty when nothing is active, so the strip vanishes.
function renderNowSummary(jobs, health) {
    const breakdown = providerBreakdown(jobs, health);
    if (!breakdown.runningTotal && !breakdown.queued && !breakdown.awaitingReview) return '';
    const pills = breakdown.running.map((row) =>
        `<span class="curator-pill curator-throttled" title="running now">${escapeHtml(row.provider)}: ${row.count}</span>`);
    if (breakdown.queued > 0) {
        pills.push(`<span class="curator-pill curator-queued" title="waiting for capacity">queued: ${breakdown.queued}</span>`);
    }
    if (breakdown.awaitingReview > 0) {
        pills.push(`<span class="curator-pill curator-fixup" title="finished jobs awaiting human review">awaiting review: ${breakdown.awaitingReview}</span>`);
    }
    return `<div class="curator-now-summary">${pills.join(' ')}</div>`;
}

if (typeof module !== 'undefined' && module.exports) module.exports = {
    shortModel,
    formatDuration,
    isActive,
    isQueuedState,
    jobStateLabel,
    jobStateClass,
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
    escapeHtml,
    reviewPillClass,
    renderAiIssues,
    providerOf,
    providerBadge,
    providerBreakdown,
    worktreeName,
    lanePriorityLabel,
    commitSubject,
    elapsedText,
    renderNowItem,
    renderRecentItem,
    renderNowSummary,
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

        function renderNow(nowJobs, health) {
            if (!nowJobs.length) {
                return `<div class="curator-card"><div class="curator-card-title">Now</div><div class="curator-empty">Nothing running.</div></div>`;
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
            const summary = renderNowSummary(nowJobs, health || {});
            return `<div class="curator-card"><div class="curator-card-title">${escapeHtml(title)}</div>${summary}${rows}</div>`;
        }

        function renderRecent(recentJobs) {
            if (!recentJobs.length) {
                return `<div class="curator-card"><div class="curator-card-title">Recent jobs</div><div class="curator-empty">No recent jobs.</div></div>`;
            }
            const rows = recentJobs.map((job) => renderRecentItem(job)).join('');
            return `<div class="curator-card"><div class="curator-card-title">Recent jobs (${recentJobs.length})</div>${rows}</div>`;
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
            box.innerHTML = `${renderReviewControls(job)}${renderJobMeta(job)}${renderAiIssues(job)}${renderFixupReasons(job)}${renderReviewNote(job)}${renderLastCommit(job)}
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

        function renderModels(trackRecord, jobs) {
            const rows = modelTableRows(trackRecord, jobs);
            const shown = new Set(rows.map((row) => row.model));
            const others = ((trackRecord && trackRecord.models) || []).filter((row) => !shown.has(row.model) && (Number(row.jobs) || 0) > 0);
            const othersLine = others.length
                ? `<div class="curator-muted" style="margin-top:0.5rem">${others.length} other model${others.length === 1 ? '' : 's'} tried on our jobs without finishing one.</div>`
                : '';
            if (!rows.length) {
                return `<div class="curator-card"><div class="curator-card-title">Models on our jobs</div><div class="curator-empty">No model track record yet.</div></div>`;
            }
            const body = rows.map((row) => `<tr>
                    <td class="curator-model">${escapeHtml(row.model)}${row.is_local ? ' <span class="curator-pill curator-ok">local</span>' : ''}</td>
                    <td>${row.jobs}</td>
                    <td>${row.finished}</td>
                    <td>${row.success_rate == null ? '-' : `${row.success_rate}%`}</td>
                    <td>${row.fallthroughs}</td>
                    <td>${escapeHtml(formatExpectedMinutes(row.expected_minutes_per_finished_job))}</td>
                    <td>${row.accepted}</td>
                    <td>${row.with_fixes}</td>
                    <td>${row.rejected}</td>
                    <td>${escapeHtml(formatPoints(row.points))}</td>
                </tr>`).join('');
            return `<div class="curator-card"><div class="curator-card-title">Models on our jobs (${rows.length})</div>
                <div class="curator-table-wrap"><table class="curator-table curator-models-table">
                <thead><tr><th>Model</th><th>Jobs</th><th>Finished</th><th>Success rate</th><th>Fall-throughs</th><th>Minutes per finished job (expected)</th><th>Accepted</th><th>With fixes</th><th>Rejected</th><th>Ranking points</th></tr></thead>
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
                        ? ` &middot; ${escapeHtml(resetCountdown(row.earliest_reset))}`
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
            return `<div class="curator-card"><div class="curator-card-title">Providers (${rows.length})</div>${items}</div>`;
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

        function renderAll(payload) {
            const jobs = (payload.jobs && payload.jobs.jobs) || [];
            const parts = splitJobs(jobs);
            const routes = (payload.routes && payload.routes.routes) || [];
            return renderBanner()
                + renderNow(parts.now, payload.health || {})
                + renderRecent(parts.recent)
                + renderModels(payload.trackRecord || {}, jobs)
                + renderProviders(payload.providerStatus || {})
                + renderPreview()
                + renderRoutes(payload.health || {}, routes);
        }

        function renderRoutes(health, rows) {
            const list = rows || [];
            const sorted = list.slice().sort((a, b) => (Number(b.free) - Number(a.free))
                || String(a.provider).localeCompare(String(b.provider))
                || String(a.native_id).localeCompare(String(b.native_id)));
            const body = sorted.map((row) => {
                const state = routeState(row);
                const eligible = row.job_eligible ? 'jobs' : (row.chat_eligible ? 'chat' : '-');
                const probing = probingRoutes.has(row.route_id);
                const probeLabel = probing ? 'Probing...' : 'Probe';
                return `<tr>
                    <td class="curator-model">${escapeHtml(row.native_id)}</td>
                    <td>${escapeHtml(row.provider)}</td>
                    <td>${row.free ? 'free' : 'paid'}</td>
                    <td><span class="curator-pill ${stateClass(state)}">${escapeHtml(state)}</span></td>
                    <td>${escapeHtml(eligible)}</td>
                    <td class="curator-muted">${escapeHtml(resetIn(row.reset_at))}</td>
                    <td><button type="button" class="btn btn-secondary curator-probe-btn" data-probe-route="${escapeHtml(row.route_id)}"${probing ? ' disabled' : ''}>${probeLabel}</button></td>
                </tr>`;
            }).join('');
            const table = sorted.length
                ? `<div class="curator-table-wrap"><table class="curator-table">
                    <thead><tr><th>Model</th><th>Provider</th><th>Tier</th><th>Probe</th><th>Eligible</th><th></th><th></th></tr></thead>
                    <tbody>${body}</tbody></table></div>`
                : '<div class="curator-empty">No routes yet. Use Refresh catalog to discover OpenCode, online and local models.</div>';
            const auth = health && health.auth ? 'token required' : 'loopback only';
            const version = health && health.version ? health.version : '';
            const db = health && health.db ? health.db : '';
            const healthCard = `<div class="curator-card curator-card-inner"><div class="curator-card-title">Service</div>
                <div class="curator-meta">alpaca-curator ${escapeHtml(version)} &middot; ${escapeHtml(auth)} &middot; store <code>${escapeHtml(db)}</code></div></div>`;
            return `<details class="curator-card curator-details"${routesOpen ? ' open' : ''}>
                <summary class="curator-summary">Routes and service</summary>
                <div class="curator-details-body">
                    ${healthCard}
                    <div class="curator-card curator-card-inner"><div class="curator-card-title">Routes (${sorted.length})</div>${table}</div>
                </div>
            </details>`;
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
        async function onRootClick(event) {
            const target = event.target instanceof Element ? event.target : null;
            if (!target) return;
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
                const [health, routes, jobs, trackRecord, providerStatus] = await Promise.all([
                    getJson('health'),
                    getJson('route-health'),
                    getJson('jobs?limit=60'),
                    getJson('track-record'),
                    getJson('provider-status').catch(() => ({ count: 0, providers: [] })),
                ]);
                errorMessage = '';
                lastPayload = { health, routes, jobs, trackRecord, providerStatus };
                const details = root.querySelector('details.curator-details:not(.curator-preview)');
                if (details) routesOpen = details.open;
                const preview = root.querySelector('details.curator-preview');
                if (preview) previewOpen = preview.open;
                root.innerHTML = renderAll(lastPayload);
                bindRootEvents();
                await restoreOpenJobs();
                updateReviewBadge(health);
                setStatus(`Updated ${new Date().toLocaleTimeString()}`);
                ensureTick();
            } catch (err) {
                // Never wipe an open panel on a transient error: keep the last
                // rendered view and show a non-destructive banner instead.
                errorMessage = err.message;
                if (lastPayload) {
                    root.innerHTML = renderAll(lastPayload);
                    bindRootEvents();
                    await restoreOpenJobs();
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
        });

        document.addEventListener('tabChanged', (event) => {
            activeTab = event.detail || '';
            if (activeTab === 'curator') {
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
