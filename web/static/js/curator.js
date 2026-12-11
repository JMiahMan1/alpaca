// Curator tab: the alpaca-curator service seen from the dashboard. Self-contained
// like whats_new.js: it owns #curator-root and only reads /api/curator/*, which
// alpaca-web relays to the service. Shows service health, per-route probe
// health (free routes first), and jobs with their event history, including
// throttle rotations.

(function () {
    const ROOT_ID = 'curator-root';
    let loading = false;
    let openJob = null;

    function escapeHtml(value) {
        return String(value == null ? '' : value)
            .replace(/&/g, '&amp;')
            .replace(/</g, '&lt;')
            .replace(/>/g, '&gt;')
            .replace(/"/g, '&quot;')
            .replace(/'/g, '&#39;');
    }

    function relTime(iso) {
        if (!iso) return '';
        const then = new Date(iso).getTime();
        if (Number.isNaN(then)) return '';
        const mins = Math.round((Date.now() - then) / 60000);
        if (mins < 1) return 'just now';
        if (mins < 60) return `${mins}m ago`;
        const hrs = Math.round(mins / 60);
        if (hrs < 48) return `${hrs}h ago`;
        return `${Math.round(hrs / 24)}d ago`;
    }

    // reset_at is epoch seconds, usually in the future.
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

    function renderHealth(health) {
        const auth = health.auth ? 'token required' : 'loopback only';
        return `<div class="curator-card"><div class="curator-card-title">Service</div>
            <div class="curator-meta">alpaca-curator ${escapeHtml(health.version)} &middot; ${escapeHtml(auth)} &middot; store <code>${escapeHtml(health.db)}</code></div></div>`;
    }

    function renderRoutes(rows) {
        if (!rows.length) {
            return `<div class="curator-card"><div class="curator-card-title">Routes</div>
                <div class="curator-empty">No routes yet. Use Refresh catalog to discover OpenCode, online and local models.</div></div>`;
        }
        const sorted = rows.slice().sort((a, b) => (Number(b.free) - Number(a.free))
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
        return `<div class="curator-card"><div class="curator-card-title">Routes (${rows.length})</div>
            <div class="curator-table-wrap"><table class="curator-table">
            <thead><tr><th>Model</th><th>Provider</th><th>Tier</th><th>Probe</th><th>Eligible</th><th></th></tr></thead>
            <tbody>${body}</tbody></table></div></div>`;
    }

    function renderJobs(jobs) {
        if (!jobs.length) {
            return `<div class="curator-card"><div class="curator-card-title">Jobs</div><div class="curator-empty">No jobs yet.</div></div>`;
        }
        const rows = jobs.map((job) => `<button type="button" class="curator-job" data-job="${escapeHtml(job.id)}">
                <span class="curator-pill ${job.state === 'failed' ? 'curator-bad' : (job.state === 'running' ? 'curator-throttled' : 'curator-ok')}">${escapeHtml(job.state)}</span>
                <span class="curator-model">${escapeHtml(job.id)}</span>
                <span class="curator-muted">${escapeHtml(job.kind || '')}</span>
                <span class="curator-muted curator-path">${escapeHtml(job.worktree || '')}</span>
                <span class="curator-when">${escapeHtml(relTime(job.updated_at || job.created_at))}</span>
            </button>
            <div class="curator-events d-none" id="curator-events-${escapeHtml(job.id)}"></div>`).join('');
        return `<div class="curator-card"><div class="curator-card-title">Jobs (${jobs.length})</div>${rows}</div>`;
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

    async function toggleJob(jobId) {
        const box = document.getElementById(`curator-events-${jobId}`);
        if (!box) return;
        if (!box.classList.contains('d-none')) {
            box.classList.add('d-none');
            openJob = null;
            return;
        }
        openJob = jobId;
        box.classList.remove('d-none');
        box.innerHTML = '<div class="curator-muted">Loading events...</div>';
        try {
            const data = await getJson(`jobs/${encodeURIComponent(jobId)}/events`);
            box.innerHTML = data.events.length ? data.events.map((event) => `<div class="curator-event">
                    <span class="curator-event-type">${escapeHtml(event.type)}</span>
                    <span class="curator-muted">${escapeHtml(eventSummary(event))}</span>
                    <span class="curator-when">${escapeHtml(relTime(event.created_at))}</span>
                </div>`).join('') : '<div class="curator-empty">No events.</div>';
        } catch (err) {
            box.innerHTML = `<div class="curator-error">${escapeHtml(err.message)}</div>`;
        }
    }

    async function load() {
        const root = document.getElementById(ROOT_ID);
        if (!root || loading) return;
        loading = true;
        const status = document.getElementById('curator-status');
        if (status) status.textContent = 'Loading...';
        try {
            const [health, routes, jobs] = await Promise.all([
                getJson('health'), getJson('route-health'), getJson('jobs'),
            ]);
            root.innerHTML = renderHealth(health) + renderRoutes(routes.routes || []) + renderJobs(jobs.jobs || []);
            root.querySelectorAll('.curator-job').forEach((btn) => {
                btn.addEventListener('click', () => toggleJob(btn.dataset.job));
            });
            if (openJob) toggleJob(openJob);
            if (status) status.textContent = `Updated ${new Date().toLocaleTimeString()}`;
        } catch (err) {
            root.innerHTML = `<div class="curator-card"><div class="curator-error">Curator unavailable: ${escapeHtml(err.message)}</div></div>`;
            if (status) status.textContent = '';
        } finally {
            loading = false;
        }
    }

    async function refreshCatalog() {
        const btn = document.getElementById('curator-refresh-catalog');
        const status = document.getElementById('curator-status');
        if (btn) btn.disabled = true;
        if (status) status.textContent = 'Refreshing catalog (can take a minute)...';
        try {
            const report = await getJson('catalog/refresh', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: '{}' });
            if (status) status.textContent = `Catalog: ${report.routes} routes (${report.inserted} new, ${report.updated} updated)`;
            await load();
        } catch (err) {
            if (status) status.textContent = `Refresh failed: ${err.message}`;
        } finally {
            if (btn) btn.disabled = false;
        }
    }

    document.addEventListener('DOMContentLoaded', () => {
        const reload = document.getElementById('curator-reload');
        if (reload) reload.addEventListener('click', load);
        const refresh = document.getElementById('curator-refresh-catalog');
        if (refresh) refresh.addEventListener('click', refreshCatalog);
    });
    document.addEventListener('tabChanged', (event) => {
        if (event.detail === 'curator') load();
    });
    window.alpacaCurator = { load };
}());
