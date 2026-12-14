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
    return ['requested', 'queued', 'running', 'cancelling'].includes(state);
}

function reviewLabel(review) {
    const decision = review && review.decision;
    if (decision === 'accepted') return 'Accepted';
    if (decision === 'accepted_with_fixes') return 'Accepted with fixes';
    if (decision === 'rejected') return 'Rejected';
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

if (typeof module !== 'undefined' && module.exports) module.exports = {
    shortModel,
    formatDuration,
    isActive,
    reviewLabel,
    qualityByModel,
    modelRows,
    splitJobs,
    nextPollDelay,
};

if (typeof document !== 'undefined') {
    (function () {
        const ROOT_ID = 'curator-root';
        let loading = false;
        let openJob = null;
        let activeTab = '';
        let pollTimer = null;
        let tickTimer = null;
        let lastPayload = null;
        const pendingCancels = new Map();
        const eventsHtml = new Map();
        let routesOpen = false;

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

        function jobStateClass(state) {
            if (isActive(state)) return 'curator-throttled';
            if (state === 'failed') return 'curator-bad';
            if (!state || state === 'unknown' || state === 'cancelled') return 'curator-unknown';
            return 'curator-ok';
        }

        function routeState(row) {
            return row.tool_state || row.text_state || row.state || 'unknown';
        }

        function commitSubject(job) {
            const value = job && job.last_commit;
            if (value == null) return '';
            if (typeof value === 'string') return value;
            return String(value.subject || value.message || value.id || '');
        }

        function elapsedText(startedAt) {
            if (!startedAt) return 'waiting';
            const then = new Date(startedAt).getTime();
            if (Number.isNaN(then)) return 'waiting';
            return formatDuration(Math.max(0, Math.floor((Date.now() - then) / 1000)));
        }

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

        function renderNow(nowJobs) {
            if (!nowJobs.length) {
                return `<div class="curator-card"><div class="curator-card-title">Now</div><div class="curator-empty">Nothing running.</div></div>`;
            }
            const rows = nowJobs.map((job) => {
                const title = (job.title || '').trim() || job.id || '';
                const model = shortModel(job.model) || (job.model || '');
                const started = job.started_at || '';
                const elapsed = elapsedText(started);
                const attempts = Number(job.attempts) || 0;
                const subject = commitSubject(job);
                const pending = pendingCancels.has(job.id);
                const cancelLabel = pending ? 'Confirm cancel' : 'Cancel';
                const cancelClass = pending ? 'curator-cancel-confirm' : '';
                return `<div class="curator-now-item" data-job="${escapeHtml(job.id)}">
                    <div class="curator-now-main">
                        <div class="curator-now-title">${escapeHtml(title)}</div>
                        <div class="curator-now-meta">
                            <span class="curator-model">${escapeHtml(model)}</span>
                            <span class="curator-pill ${jobStateClass(job.state)}">${escapeHtml(job.state || 'unknown')}</span>
                            <span class="curator-muted">elapsed <span class="curator-elapsed" data-started-at="${escapeHtml(started)}">${escapeHtml(elapsed)}</span></span>
                            <span class="curator-muted">attempts ${attempts}</span>
                        </div>
                        ${subject ? `<div class="curator-muted curator-now-commit">last commit: ${escapeHtml(subject)}</div>` : ''}
                    </div>
                    <div class="curator-now-actions">
                        <button type="button" class="btn btn-secondary curator-cancel-btn ${cancelClass}" data-cancel-job="${escapeHtml(job.id)}">${cancelLabel}</button>
                    </div>
                </div>`;
            }).join('');
            return `<div class="curator-card"><div class="curator-card-title">Now (${nowJobs.length})</div>${rows}</div>`;
        }

        function renderRecent(recentJobs) {
            if (!recentJobs.length) {
                return `<div class="curator-card"><div class="curator-card-title">Recent jobs</div><div class="curator-empty">No recent jobs.</div></div>`;
            }
            const rows = recentJobs.map((job) => {
                const title = (job.title || '').trim() || job.id || '';
                const model = shortModel(job.model) || (job.model || '');
                const runTime = job.run_seconds == null ? '-' : formatDuration(job.run_seconds);
                const fixups = Array.isArray(job.fixups) ? job.fixups : [];
                const fixupPill = fixups.length > 0 ? `<span class="curator-pill curator-fixup">Fix-ups ${fixups.length}</span>` : '';
                const review = reviewLabel(job.review);
                const reviewPillClass = review === 'Accepted' ? 'curator-ok'
                    : (review === 'Accepted with fixes' ? 'curator-throttled'
                        : (review === 'Rejected' ? 'curator-bad' : 'curator-unknown'));
                return `<button type="button" class="curator-job" data-job="${escapeHtml(job.id)}">
                        <span class="curator-job-line1">
                            <span class="curator-pill ${jobStateClass(job.state)}">${escapeHtml(job.state || 'unknown')}</span>
                            <span class="curator-job-title">${escapeHtml(title)}</span>
                        </span>
                        <span class="curator-job-line2">
                            <span class="curator-muted curator-model">${escapeHtml(model)}</span>
                            <span class="curator-muted">${escapeHtml(runTime)}</span>
                            ${fixupPill}
                            <span class="curator-pill ${reviewPillClass}">${escapeHtml(review)}</span>
                        </span>
                    </button>
                    <div class="curator-events d-none" id="curator-events-${escapeHtml(job.id)}"></div>`;
            }).join('');
            return `<div class="curator-card"><div class="curator-card-title">Recent jobs (${recentJobs.length})</div>${rows}</div>`;
        }

        function renderFixupReasons(job) {
            const fixups = Array.isArray(job.fixups) ? job.fixups : [];
            if (!fixups.length) return '<div class="curator-muted">No fix-ups.</div>';
            const items = fixups.map((reason) => `<li>${escapeHtml(reason)}</li>`).join('');
            return `<div class="curator-detail-block"><div class="curator-detail-label">Fix-up reasons</div><ul class="curator-fixup-list">${items}</ul></div>`;
        }

        function renderReviewNote(job) {
            const note = job && job.review && job.review.note;
            if (!note) return '<div class="curator-muted">No review note.</div>';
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

        async function toggleJob(jobId) {
            const box = document.getElementById(`curator-events-${jobId}`);
            if (!box) return;
            if (!box.classList.contains('d-none')) {
                box.classList.add('d-none');
                box.innerHTML = '';
                if (openJob === jobId) openJob = null;
                return;
            }
            openJob = jobId;
            box.classList.remove('d-none');
            const job = ((lastPayload && lastPayload.jobs && lastPayload.jobs.jobs) || []).find((item) => item.id === jobId) || {};
            const previous = eventsHtml.get(jobId) || '<div class="curator-muted">Loading events...</div>';
            box.innerHTML = `${renderFixupReasons(job)}${renderReviewNote(job)}${renderLastCommit(job)}
                <div class="curator-detail-block"><div class="curator-detail-label">Events</div>${previous}</div>`;
            try {
                const data = await getJson(`jobs/${encodeURIComponent(jobId)}/events`);
                const events = (data && data.events) || [];
                const eventsBlock = box.querySelector('.curator-detail-block:last-child');
                const html = renderEventList(events);
                eventsHtml.set(jobId, html);
                if (eventsBlock) {
                    eventsBlock.innerHTML = `<div class="curator-detail-label">Events</div>${html}`;
                }
            } catch (err) {
                const eventsBlock = box.querySelector('.curator-detail-block:last-child');
                if (eventsBlock) {
                    eventsBlock.innerHTML = `<div class="curator-detail-label">Events</div><div class="curator-error">${escapeHtml(err.message)}</div>`;
                }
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
            const rows = modelRows(trackRecord, jobs);
            const shown = new Set(rows.map((row) => row.model));
            const others = ((trackRecord && trackRecord.models) || []).filter((row) => !shown.has(row.model) && (Number(row.jobs) || 0) > 0);
            const othersLine = others.length
                ? `<div class="curator-muted" style="margin-top:0.5rem">${others.length} other model${others.length === 1 ? '' : 's'} tried on our jobs without finishing one.</div>`
                : '';
            if (!rows.length) {
                return `<div class="curator-card"><div class="curator-card-title">Models on our jobs</div><div class="curator-empty">No model track record yet.</div></div>`;
            }
            const body = rows.map((row) => `<tr>
                    <td class="curator-model">${escapeHtml(row.model)}</td>
                    <td>${row.jobs}</td>
                    <td>${row.finished}</td>
                    <td>${escapeHtml(formatExpectedMinutes(row.expected_minutes_per_finished_job))}</td>
                    <td>${row.accepted}</td>
                    <td>${row.with_fixes}</td>
                    <td>${row.rejected}</td>
                    <td>${escapeHtml(formatPoints(row.points))}</td>
                </tr>`).join('');
            return `<div class="curator-card"><div class="curator-card-title">Models on our jobs (${rows.length})</div>
                <div class="curator-table-wrap"><table class="curator-table curator-models-table">
                <thead><tr><th>Model</th><th>Jobs</th><th>Finished</th><th>Minutes per finished job (expected)</th><th>Accepted</th><th>With fixes</th><th>Rejected</th><th>Ranking points</th></tr></thead>
                <tbody>${body}</tbody></table></div>${othersLine}</div>`;
        }

        function renderAll(payload) {
            const jobs = (payload.jobs && payload.jobs.jobs) || [];
            const parts = splitJobs(jobs);
            const routes = (payload.routes && payload.routes.routes) || [];
            return renderNow(parts.now)
                + renderRecent(parts.recent)
                + renderModels(payload.trackRecord || {}, jobs)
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
                return `<tr>
                    <td class="curator-model">${escapeHtml(row.native_id)}</td>
                    <td>${escapeHtml(row.provider)}</td>
                    <td>${row.free ? 'free' : 'paid'}</td>
                    <td><span class="curator-pill ${stateClass(state)}">${escapeHtml(state)}</span></td>
                    <td>${escapeHtml(eligible)}</td>
                    <td class="curator-muted">${escapeHtml(resetIn(row.reset_at))}</td>
                </tr>`;
            }).join('');
            const table = sorted.length
                ? `<div class="curator-table-wrap"><table class="curator-table">
                    <thead><tr><th>Model</th><th>Provider</th><th>Tier</th><th>Probe</th><th>Eligible</th><th></th></tr></thead>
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

        function bindEvents() {
            const root = document.getElementById(ROOT_ID);
            if (!root) return;
            root.querySelectorAll('.curator-job').forEach((btn) => {
                btn.addEventListener('click', () => toggleJob(btn.dataset.job));
            });
            root.querySelectorAll('[data-cancel-job]').forEach((btn) => {
                btn.addEventListener('click', async (e) => {
                    e.preventDefault();
                    e.stopPropagation();
                    const jobId = btn.getAttribute('data-cancel-job');
                    if (!jobId) return;
                    if (pendingCancels.has(jobId)) {
                        btn.disabled = true;
                        await doCancel(jobId);
                        return;
                    }
                    armCancel(jobId, btn);
                });
            });
        }

        async function restoreOpenJob() {
            if (!openJob) return;
            const box = document.getElementById(`curator-events-${openJob}`);
            if (!box) {
                openJob = null;
                return;
            }
            const jobId = openJob;
            openJob = null;
            try {
                await toggleJob(jobId);
            } catch (_err) {
                openJob = null;
            }
        }

        async function load(manual) {
            const root = document.getElementById(ROOT_ID);
            if (!root || loading) return;
            loading = true;
            if (manual) setStatus('Loading...');
            try {
                const [health, routes, jobs, trackRecord] = await Promise.all([
                    getJson('health'),
                    getJson('route-health'),
                    getJson('jobs?limit=60'),
                    getJson('track-record'),
                ]);
                lastPayload = { health, routes, jobs, trackRecord };
                const details = root.querySelector('details.curator-details');
                if (details) routesOpen = details.open;
                root.innerHTML = renderAll(lastPayload);
                bindEvents();
                await restoreOpenJob();
                setStatus(`Updated ${new Date().toLocaleTimeString()}`);
                ensureTick();
            } catch (err) {
                root.innerHTML = `<div class="curator-card"><div class="curator-error">Curator unavailable: ${escapeHtml(err.message)}</div></div>`;
                if (manual) setStatus('');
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
            const reload = document.getElementById('curator-reload');
            if (reload) reload.addEventListener('click', () => load(true));
            const refresh = document.getElementById('curator-refresh-catalog');
            if (refresh) refresh.addEventListener('click', refreshCatalog);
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
