// Optional "What's New" plugin frontend. Self-contained: it owns the tab it
// renders into (#whats-new-root) and never touches the shared dashboard logic.
// Reads the cached /api/whats-new snapshot and renders three cards, with a
// manual refresh that re-fetches in the background.

(function () {
    const ROOT_ID = 'whats-new-root';
    const REFRESH_BTN_ID = 'whats-new-refresh';
    const BENCH_DIV_ID = 'whats-new-benchmarks';
    const PROVIDER_DIV_ID = 'whats-new-providers';
    const HF_DIV_ID = 'whats-new-hf';
    const ERROR_DIV_ID = 'whats-new-error';

    function escapeHtml(value) {
        return String(value == null ? '' : value)
            .replace(/&/g, '&amp;')
            .replace(/</g, '&lt;')
            .replace(/>/g, '&gt;')
            .replace(/"/g, '&quot;')
            .replace(/'/g, '&#39;');
    }

    function fmtNum(value) {
        const n = Number(value);
        return Number.isFinite(n) ? n.toLocaleString() : '0';
    }

    function relTime(iso) {
        if (!iso) return '';
        const then = new Date(iso).getTime();
        if (Number.isNaN(then)) return '';
        const mins = Math.round((Date.now() - then) / 60000);
        if (mins < 1) return 'just now';
        if (mins < 60) return `${mins}m ago`;
        const hrs = Math.round(mins / 60);
        if (hrs < 24) return `${hrs}h ago`;
        const days = Math.round(hrs / 24);
        if (days < 30) return `${days}d ago`;
        const months = Math.round(days / 30);
        if (months < 12) return `${months}mo ago`;
        return `${Math.round(months / 12)}y ago`;
    }

    function card(title, bodyHtml) {
        return `<div class="whats-new-card"><div class="whats-new-card-title">${escapeHtml(title)}</div><div class="whats-new-card-body">${bodyHtml}</div></div>`;
    }

    function renderBenchmarks(data) {
        const section = (data && data.benchmarks) || {};
        const suites = Array.isArray(section.suites) ? section.suites : [];
        const generatedAt = section.generated_at || (data && data.generated_at);
        if (!suites.length) {
            return card('Latest Benchmarks', '<div class="whats-new-empty">No benchmark runs yet.</div>');
        }
        const suiteBlocks = suites
            .map((suite) => {
                const top = Array.isArray(suite.top_models) ? suite.top_models : [];
                const rows = top
                    .map(
                        (m) => `
                        <li class="whats-new-row">
                            <span class="whats-new-model">${escapeHtml(m.model)}</span>
                            <span class="whats-new-metric">score ${escapeHtml(fmtNum(m.score))}</span>
                            <span class="whats-new-metric">pass ${escapeHtml(fmtNum(m.pass_rate))}%</span>
                            <span class="whats-new-metric">${escapeHtml(fmtNum(m.tokens_per_sec))} tok/s</span>
                            <span class="whats-new-metric">delta ${escapeHtml(m.delta == null ? 'n/a' : m.delta)}</span>
                        </li>`
                    )
                    .join('');
                const when = suite.run_date ? `<span class="whats-new-when">run ${escapeHtml(relTime(suite.run_date))}</span>` : '';
                return `<div class="whats-new-suite"><div class="whats-new-suite-name">${escapeHtml(suite.type)}</div><ul class="whats-new-list">${rows}</ul>${when}</div>`;
            })
            .join('');
        return card('Latest Benchmarks', `<div class="whats-new-suites">${suiteBlocks}</div>`);
    }

    function renderProviders(data) {
        const section = (data && data.provider_models) || {};
        const fresh = Array.isArray(section.new) ? section.new : [];
        if (!fresh.length) {
            return card('New Models', '<div class="whats-new-empty">No new models across providers.</div>');
        }
        const rows = fresh
            .map(
                (m) => `
                <li class="whats-new-row">
                    <span class="whats-new-model">${escapeHtml(m.id)}</span>
                    <span class="whats-new-metric">${escapeHtml(m.provider || '')}</span>
                    <span class="whats-new-metric">${m.free ? 'free' : 'paid'}</span>
                    <span class="whats-new-metric">ctx ${escapeHtml(fmtNum(m.context_length))}</span>
                    <span class="whats-new-when">${escapeHtml(relTime(m.first_seen_at))}</span>
                </li>`
            )
            .join('');
        const note = Array.isArray(section.seen) ? '' : '';
        return card('New Models', `<ul class="whats-new-list">${rows}</ul>${note}`);
    }

    function renderHf(data) {
        const section = (data && data.hf_models) || {};
        const picks = Array.isArray(section.picks) ? section.picks : [];
        const error = section.error;
        if (error) {
            return card('Hugging Face Fits', `<div class="whats-new-unavailable">${escapeHtml(error)}</div>`);
        }
        if (!picks.length) {
            return card('Hugging Face Fits', '<div class="whats-new-empty">No recent GGUF picks right now.</div>');
        }
        const rows = picks
            .map(
                (p) => `
                <li class="whats-new-row">
                    <span class="whats-new-model">${escapeHtml(p.repo)}</span>
                    <span class="whats-new-metric">${escapeHtml(p.quant || '')}</span>
                    <span class="whats-new-metric">${escapeHtml(fmtNum(p.size_gb))} GB</span>
                    <span class="whats-new-metric">${escapeHtml(fmtNum(p.downloads))} dl</span>
                    <span class="whats-new-metric">${escapeHtml(fmtNum(p.likes))} likes</span>
                    <span class="whats-new-metric">${escapeHtml(p.fits || '')}</span>
                    ${p.installed ? '<span class="whats-new-metric">installed</span>' : ''}
                </li>`
            )
            .join('');
        return card('Hugging Face Fits', `<ul class="whats-new-list">${rows}</ul>`);
    }

    function renderError(data) {
        const errors = (data && data.errors) || {};
        const keys = Object.keys(errors);
        if (!keys.length) return '';
        const items = keys.map((k) => `<div class="whats-new-error-item">${escapeHtml(k)}: ${escapeHtml(errors[k])}</div>`).join('');
        return `<div class="whats-new-error">${items}</div>`;
    }

    function renderSnapshot(data) {
        if (!data) return '';
        const root = document.getElementById(ROOT_ID);
        if (!root) return '';
        root.innerHTML = `
            <div class="whats-new-header">
                <div class="whats-new-title">What&#39;s New</div>
                <button id="${REFRESH_BTN_ID}" class="btn btn-secondary btn-sm" type="button">Refresh</button>
            </div>
            <div id="${BENCH_DIV_ID}"></div>
            <div id="${PROVIDER_DIV_ID}"></div>
            <div id="${HF_DIV_ID}"></div>
            <div id="${ERROR_DIV_ID}" class="d-none"></div>
        `;
        const benchEl = document.getElementById(BENCH_DIV_ID);
        const providerEl = document.getElementById(PROVIDER_DIV_ID);
        const hfEl = document.getElementById(HF_DIV_ID);
        const errorEl = document.getElementById(ERROR_DIV_ID);
        if (benchEl) benchEl.innerHTML = renderBenchmarks(data);
        if (providerEl) providerEl.innerHTML = renderProviders(data);
        if (hfEl) hfEl.innerHTML = renderHf(data);
        if (errorEl) errorEl.classList.toggle('d-none', !Object.keys((data && data.errors) || {}).length);
    }

    async function loadWhatsNew() {
        try {
            const res = await fetch('/api/whats-new', { headers: { 'Cache-Control': 'no-cache' } });
            if (res.status === 404) {
                hideTab();
                return;
            }
            const data = await res.json();
            renderSnapshot(data);
            if (data && data.errors && Object.keys(data.errors).length) {
                const errorEl = document.getElementById(ERROR_DIV_ID);
                if (errorEl) errorEl.classList.remove('d-none');
            }
        } catch (err) {
            hideTab();
        }
    }

    async function refreshWhatsNew() {
        try {
            const res = await fetch('/api/whats-new/refresh', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
            });
            const data = await res.json().catch(() => ({}));
            if (data && data.started) {
                await loadWhatsNew();
            }
        } catch (err) {
            // Refresh is best-effort; the cached view stays on screen.
        }
    }

    function hideTab() {
        const tab = document.getElementById('tab-btn-whats-new');
        const view = document.getElementById('view-whats-new');
        if (tab) tab.style.display = 'none';
        if (view) view.classList.add('d-none');
    }

    function init() {
        const root = document.getElementById(ROOT_ID);
        if (!root) {
            hideTab();
            return;
        }
        const refreshBtn = document.getElementById(REFRESH_BTN_ID);
        if (refreshBtn) {
            refreshBtn.addEventListener('click', () => {
                refreshWhatsNew();
            });
        }
        loadWhatsNew();
    }

    document.addEventListener('DOMContentLoaded', init);
})();
