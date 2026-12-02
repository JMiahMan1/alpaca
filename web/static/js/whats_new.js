// Optional "What's New" plugin frontend. Self-contained: it owns the tab it
// renders into (#whats-new-root) and never touches the shared dashboard logic.
// Reads the cached /api/whats-new snapshot and renders three cards, with a
// manual refresh that re-fetches in the background and per-pick pull buttons
// that POST /api/models/pull exactly like the dashboard's HF browser.

(function () {
    const ROOT_ID = 'whats-new-root';
    const REFRESH_BTN_ID = 'whats-new-refresh';
    const BENCH_DIV_ID = 'whats-new-benchmarks';
    const PROVIDER_DIV_ID = 'whats-new-providers';
    const HF_DIV_ID = 'whats-new-hf';
    const ERROR_DIV_ID = 'whats-new-error';
    const PULL_STATUS_ID = 'whats-new-pull-status';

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

    function localName(pick) {
        // Same alias the dashboard derives for an HF file pull.
        const stem = String(pick && pick.filename ? pick.filename : '')
            .replace(/\.(gguf|safetensors)$/i, '')
            .toLowerCase()
            .replace(/[^a-z0-9\-]/g, '-');
        return stem || String((pick && pick.repo) || '');
    }

    function renderBenchmarks(data) {
        const section = (data && data.benchmarks) || {};
        const suites = Array.isArray(section.suites) ? section.suites : [];
        if (!suites.length) {
            if (section.error) {
                return card('Latest Benchmarks', `<div class="whats-new-unavailable">${escapeHtml(section.error)}</div>`);
            }
            return card('Latest Benchmarks', '<div class="whats-new-empty">No benchmark runs yet.</div>');
        }
        const suiteBlocks = suites
            .map((suite) => {
                if (suite.error) {
                    return `<div class="whats-new-suite"><div class="whats-new-suite-name">${escapeHtml(suite.type)}</div><div class="whats-new-unavailable">${escapeHtml(suite.error)}</div></div>`;
                }
                const top = Array.isArray(suite.top_models) ? suite.top_models : [];
                if (!top.length) {
                    return `<div class="whats-new-suite"><div class="whats-new-suite-name">${escapeHtml(suite.type)}</div><div class="whats-new-empty">No complete runs yet.</div></div>`;
                }
                const rows = top
                    .map((m) => {
                        const score = m.score == null ? '-' : fmtNum(m.score);
                        const pass =
                            m.pass_rate == null
                                ? ''
                                : `<span class="whats-new-metric">pass ${escapeHtml(fmtNum(m.pass_rate))}%</span>`;
                        const tps =
                            m.tokens_per_sec == null || Number(m.tokens_per_sec) <= 0
                                ? ''
                                : `<span class="whats-new-metric">${escapeHtml(fmtNum(m.tokens_per_sec))} tok/s</span>`;
                        const delta =
                            m.delta == null
                                ? 'n/a'
                                : `${m.delta > 0 ? '+' : ''}${escapeHtml(String(m.delta))}`;
                        return `
                        <li class="whats-new-row">
                            <span class="whats-new-model">${escapeHtml(m.model)}</span>
                            <span class="whats-new-metric">score ${escapeHtml(score)}</span>
                            ${pass}
                            ${tps}
                            <span class="whats-new-metric">since last refresh ${delta}</span>
                        </li>`;
                    })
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
        const note = section.note
            ? `<div class="whats-new-note">${escapeHtml(section.note)}</div>`
            : '';
        if (!fresh.length) {
            return card('New Models', note || '<div class="whats-new-empty">No new models across providers.</div>');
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
            .map((p) => {
                let action = '';
                if (!p.installed) {
                    if (p.pull_model) {
                        action = `<button type="button" class="btn btn-primary btn-sm whats-new-pull-btn" data-pull-model="${escapeHtml(p.pull_model)}" data-pull-name="${escapeHtml(localName(p))}">Pull</button>`;
                    } else {
                        // No file could be resolved: never send an empty filename.
                        // Send the user to the repo's file browser instead.
                        const repoPage = `https://huggingface.co/${escapeHtml(p.repo)}/tree/main`;
                        action = `<a class="btn btn-secondary btn-sm whats-new-choose-file" href="${repoPage}" target="_blank" rel="noopener noreferrer">Choose a file</a>`;
                    }
                }
                const installed = p.installed ? '<span class="whats-new-metric">installed</span>' : '';
                const sizeLabel = `${fmtNum(p.size_gb)} GB${p.size_estimated ? ' est.' : ''}`;
                return `
                <li class="whats-new-row">
                    <span class="whats-new-model">${escapeHtml(p.repo)}</span>
                    <span class="whats-new-metric">${escapeHtml(p.quant || '')}</span>
                    <span class="whats-new-metric">${escapeHtml(sizeLabel)}</span>
                    <span class="whats-new-metric">${escapeHtml(fmtNum(p.downloads))} dl</span>
                    <span class="whats-new-metric">${escapeHtml(fmtNum(p.likes))} likes</span>
                    <span class="whats-new-metric">${escapeHtml(p.fits || '')}</span>
                    ${installed}
                    ${action}
                </li>`;
            })
            .join('');
        const status = `<div id="${PULL_STATUS_ID}" class="whats-new-pull-status" role="status"></div>`;
        return card('Hugging Face Fits', `<ul class="whats-new-list">${rows}</ul>${status}`);
    }

    function setPullStatus(text) {
        const status = document.getElementById(PULL_STATUS_ID);
        if (status) status.textContent = text || '';
    }

    async function pullPick(btn) {
        const model = btn.getAttribute('data-pull-model');
        const alias = btn.getAttribute('data-pull-name') || '';
        if (!model) return;
        btn.disabled = true;
        btn.textContent = 'Pulling...';
        try {
            const res = await fetch('/api/models/pull', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ model: model, source: 'huggingface', local_name: alias }),
            });
            if (res.status === 409) {
                btn.textContent = 'Already downloading';
                setPullStatus('That model is already being downloaded.');
                return;
            }
            if (!res.ok) {
                btn.disabled = false;
                btn.textContent = 'Pull';
                setPullStatus(`Pull failed (HTTP ${res.status}).`);
                return;
            }
            btn.textContent = 'Pull started';
            setPullStatus(`Pull started for ${model}.`);
        } catch (err) {
            btn.disabled = false;
            btn.textContent = 'Pull';
            setPullStatus('Pull failed: network error.');
        }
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
        // Delegated on the persistent root so pull buttons survive re-renders.
        root.addEventListener('click', (event) => {
            const target = event.target;
            const btn = target && target.closest ? target.closest('.whats-new-pull-btn') : null;
            if (btn) pullPick(btn);
        });
        loadWhatsNew();
    }

    document.addEventListener('DOMContentLoaded', init);
})();
