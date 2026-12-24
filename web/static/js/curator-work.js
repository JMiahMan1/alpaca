/* The "Work done" tab: calm numbers about finished features. */
(function () {
    'use strict';

    const PERIODS = [
        { id: 'hour', label: 'Hours' },
        { id: 'day', label: 'Days' },
        { id: 'week', label: 'Weeks' },
    ];

    const state = {
        by: 'day',
        project: '',
        view: 'chart',
        tz: Intl.DateTimeFormat().resolvedOptions().timeZone || 'UTC',
        summary: null,
        summaryError: '',
        range: null,
        rangeError: '',
        finished: null,
        finishedError: '',
        projects: [],
        loading: false,
        selectedBar: -1,
    };

    function el(tag, className, text) {
        const node = document.createElement(tag);
        if (className) node.className = className;
        if (text !== undefined && text !== null) node.textContent = text;
        return node;
    }

    function clear(node) {
        while (node && node.firstChild) node.removeChild(node.firstChild);
    }

    function fmtNumber(value) {
        if (value === null || value === undefined || value === '') return 'unknown';
        const n = Number(value);
        if (!Number.isFinite(n)) return 'unknown';
        return n.toLocaleString('en-US');
    }

    function fmtHours(seconds) {
        if (seconds === null || seconds === undefined || seconds === '') return 'unknown';
        const n = Number(seconds);
        if (!Number.isFinite(n)) return 'unknown';
        if (n === 0) return '0';
        const h = n / 3600;
        if (h >= 10) return h.toFixed(0);
        if (h >= 1) return h.toFixed(1).replace(/\.0$/, '');
        const m = Math.round(n / 60);
        if (m < 1) return '<1m';
        return `${m}m`;
    }

    function fmtDuration(seconds) {
        if (seconds === null || seconds === undefined || seconds === '') return 'unknown';
        const n = Number(seconds);
        if (!Number.isFinite(n) || n < 0) return 'unknown';
        if (n < 60) return `${Math.round(n)}s`;
        const m = Math.floor(n / 60);
        if (m < 60) return `${m}m`;
        const h = Math.floor(m / 60);
        const rem = m % 60;
        if (h < 24) return rem ? `${h}h ${rem}m` : `${h}h`;
        const d = Math.floor(h / 24);
        const rh = h % 24;
        return rh ? `${d}d ${rh}h` : `${d}d`;
    }

    function fmtWhen(iso) {
        if (!iso) return 'unknown';
        const d = new Date(iso);
        if (Number.isNaN(d.getTime())) return 'unknown';
        const now = new Date();
        const sameDay = d.getFullYear() === now.getFullYear() && d.getMonth() === now.getMonth() && d.getDate() === now.getDate();
        const time = d.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
        if (sameDay) return `Today ${time}`;
        const yesterday = new Date(now);
        yesterday.setDate(now.getDate() - 1);
        const sameYesterday = d.getFullYear() === yesterday.getFullYear() && d.getMonth() === yesterday.getMonth() && d.getDate() === yesterday.getDate();
        if (sameYesterday) return `Yesterday ${time}`;
        return d.toLocaleDateString([], { month: 'short', day: 'numeric' }) + `, ${time}`;
    }

    function fmtDelta(value) {
        if (value === null || value === undefined) return { text: 'no previous period', cls: 'work-delta-none' };
        const n = Number(value);
        if (!Number.isFinite(n)) return { text: 'no previous period', cls: 'work-delta-none' };
        if (n === 0) return { text: 'same as before', cls: 'work-delta-flat' };
        if (n > 0) return { text: `+${n.toLocaleString('en-US')} vs before`, cls: 'work-delta-up' };
        return { text: `${n.toLocaleString('en-US')} vs before`, cls: 'work-delta-down' };
    }

    function fmtHoursDelta(currentSeconds, previousSeconds) {
        if (currentSeconds === null || currentSeconds === undefined || previousSeconds === null || previousSeconds === undefined) {
            return { text: 'no previous period', cls: 'work-delta-none' };
        }
        const delta = Number(currentSeconds) - Number(previousSeconds);
        if (!Number.isFinite(delta)) return { text: 'no previous period', cls: 'work-delta-none' };
        if (delta === 0) return { text: 'same as before', cls: 'work-delta-flat' };
        const label = fmtHours(Math.abs(delta));
        if (delta > 0) return { text: `+${label} vs before`, cls: 'work-delta-up' };
        return { text: `-${label} vs before`, cls: 'work-delta-down' };
    }

    function linesTotal(row) {
        if (!row) return null;
        const a = row.lines_added;
        const r = row.lines_removed;
        const aKnown = a !== null && a !== undefined && Number.isFinite(Number(a));
        const rKnown = r !== null && r !== undefined && Number.isFinite(Number(r));
        if (!aKnown && !rKnown) return null;
        return (aKnown ? Number(a) : 0) + (rKnown ? Number(r) : 0);
    }

    function linesDisplay(row) {
        const total = linesTotal(row);
        const unknown = Number((row && row.lines_added_unknown) || 0) + Number((row && row.lines_removed_unknown) || 0);
        if (total === null && unknown > 0) return 'unknown';
        if (total === null) return '0';
        const base = total.toLocaleString('en-US');
        if (unknown > 0) return `${base} (${unknown} unknown)`;
        return base;
    }

    function linesDelta(row, prev) {
        const cur = linesTotal(row);
        const before = linesTotal(prev);
        if (cur === null || before === null) return { text: 'no previous period', cls: 'work-delta-none' };
        return fmtDelta(cur - before);
    }

    function readHash() {
        const hash = window.location.hash || '';
        if (!hash.startsWith('#work')) return;
        const q = hash.indexOf('?');
        if (q === -1) return;
        const params = new URLSearchParams(hash.slice(q + 1));
        const by = params.get('by');
        if (PERIODS.some((p) => p.id === by)) state.by = by;
        const project = params.get('project');
        if (project !== null) state.project = project;
        const view = params.get('view');
        if (view === 'chart' || view === 'table') state.view = view;
    }

    function writeHash() {
        const params = new URLSearchParams();
        params.set('by', state.by);
        if (state.project) params.set('project', state.project);
        if (state.view !== 'chart') params.set('view', state.view);
        const next = `#work?${params.toString()}`;
        if (window.location.hash !== next) {
            history.replaceState(null, '', next);
        }
    }

    function startOfToday() {
        const now = new Date();
        return new Date(now.getFullYear(), now.getMonth(), now.getDate(), 0, 0, 0, 0);
    }

    function startOfWeek() {
        const now = new Date();
        const day = (now.getDay() + 6) % 7; // Monday = 0
        const start = new Date(now.getFullYear(), now.getMonth(), now.getDate() - day, 0, 0, 0, 0);
        return start;
    }

    function rangeForBy(by) {
        const now = new Date();
        const end = now.toISOString();
        let start;
        if (by === 'hour') {
            start = new Date(now.getTime() - 24 * 3600 * 1000).toISOString();
        } else if (by === 'day') {
            start = new Date(now.getTime() - 14 * 24 * 3600 * 1000).toISOString();
        } else {
            start = new Date(now.getTime() - 12 * 7 * 24 * 3600 * 1000).toISOString();
        }
        return { from: start, to: end };
    }

    async function getJson(path) {
        const res = await fetch(`/api/curator/${path}`);
        let body = {};
        try { body = await res.json(); } catch (_e) { body = {}; }
        if (!res.ok) {
            const msg = body.error || body.detail || `HTTP ${res.status}`;
            throw new Error(typeof msg === 'string' ? msg : JSON.stringify(msg));
        }
        return body;
    }

    function buildWorkQuery(by, from, to, project) {
        const params = new URLSearchParams();
        params.set('by', by);
        params.set('from', from);
        params.set('to', to);
        params.set('tz', state.tz);
        if (project) params.set('project', project);
        return `work?${params.toString()}`;
    }

    function buildFinishedQuery(from, to, project) {
        const params = new URLSearchParams();
        params.set('from', from);
        params.set('to', to);
        params.set('limit', '200');
        if (project) params.set('project', project);
        return `work/finished?${params.toString()}`;
    }

    async function loadSummary() {
        const now = new Date();
        const todayFrom = startOfToday().toISOString();
        const weekFrom = startOfWeek().toISOString();
        const to = now.toISOString();
        const [today, week] = await Promise.all([
            getJson(buildWorkQuery('day', todayFrom, to, '')),
            getJson(buildWorkQuery('week', weekFrom, to, '')),
        ]);
        return { today, week };
    }

    async function loadRange() {
        const { from, to } = rangeForBy(state.by);
        return getJson(buildWorkQuery(state.by, from, to, state.project));
    }

    async function loadFinished() {
        const { from, to } = rangeForBy(state.by);
        return getJson(buildFinishedQuery(from, to, state.project));
    }

    function statValue(key, row) {
        if (!row) return null;
        if (key === 'features') return row.features_finished;
        if (key === 'jobs') return row.jobs_finished;
        if (key === 'lines') return linesTotal(row);
        if (key === 'hours') return row.model_work_seconds;
        return null;
    }

    function statDisplay(key, row) {
        if (!row) return 'unknown';
        if (key === 'features' || key === 'jobs') {
            const v = row[key === 'features' ? 'features_finished' : 'jobs_finished'];
            return fmtNumber(v);
        }
        if (key === 'lines') return linesDisplay(row);
        if (key === 'hours') return fmtHours(row.model_work_seconds);
        return 'unknown';
    }

    function statDelta(key, row, prev) {
        if (!row) return { text: 'no previous period', cls: 'work-delta-none' };
        if (key === 'lines') return linesDelta(row, prev);
        if (key === 'hours') {
            const cur = row.model_work_seconds;
            const before = prev ? prev.model_work_seconds : null;
            return fmtHoursDelta(cur, before);
        }
        const field = key === 'features' ? 'features_finished' : 'jobs_finished';
        const cur = row[field];
        const before = prev ? prev[field] : null;
        if (cur === null || cur === undefined || before === null || before === undefined) {
            return { text: 'no previous period', cls: 'work-delta-none' };
        }
        return fmtDelta(Number(cur) - Number(before));
    }

    function summaryCard(title, periodRow, prevRow) {
        const card = el('section', 'work-summary-card');
        card.appendChild(el('p', 'work-summary-label', title));
        const stats = [
            { key: 'features', label: 'Finished features' },
            { key: 'jobs', label: 'Jobs' },
            { key: 'lines', label: 'Lines' },
            { key: 'hours', label: 'Model hours' },
        ];
        const grid = el('div', 'work-summary-grid');
        stats.forEach((s) => {
            const item = el('div', 'work-stat');
            item.appendChild(el('div', 'work-stat-value', statDisplay(s.key, periodRow)));
            item.appendChild(el('div', 'work-stat-label', s.label));
            const delta = statDelta(s.key, periodRow, prevRow);
            const deltaEl = el('div', `work-delta ${delta.cls}`, delta.text);
            item.appendChild(deltaEl);
            grid.appendChild(item);
        });
        card.appendChild(grid);
        return card;
    }

    function renderSummary(container) {
        const wrap = el('div', 'work-summary');
        if (state.summaryError) {
            wrap.appendChild(renderError(state.summaryError, () => {
                state.summaryError = '';
                refresh(container);
            }));
            return wrap;
        }
        const summary = state.summary;
        if (!summary) {
            wrap.appendChild(el('div', 'work-muted', 'Loading summary...'));
            return wrap;
        }
        const todayPeriods = (summary.today && summary.today.periods) || [];
        const weekPeriods = (summary.week && summary.week.periods) || [];
        const todayRow = todayPeriods.length ? todayPeriods[todayPeriods.length - 1] : null;
        const todayPrev = todayPeriods.length > 1 ? todayPeriods[todayPeriods.length - 2] : (summary.today && summary.today.totals_change ? null : null);
        // The API gives change on the period row (vs previous period). Use it.
        // For the "Today" card we want the single current period and its change.
        const weekRow = weekPeriods.length ? weekPeriods[weekPeriods.length - 1] : null;

        // Build cards using period.change when available
        wrap.appendChild(summaryCardWithChange('Today', todayRow));
        wrap.appendChild(summaryCardWithChange('This week', weekRow));
        return wrap;
    }

    function summaryCardWithChange(title, periodRow) {
        const card = el('section', 'work-summary-card');
        card.appendChild(el('p', 'work-summary-label', title));
        const stats = [
            { key: 'features', label: 'Finished features' },
            { key: 'jobs', label: 'Jobs' },
            { key: 'lines', label: 'Lines' },
            { key: 'hours', label: 'Model hours' },
        ];
        const grid = el('div', 'work-summary-grid');
        stats.forEach((s) => {
            const item = el('div', 'work-stat');
            item.appendChild(el('div', 'work-stat-value', statDisplay(s.key, periodRow)));
            item.appendChild(el('div', 'work-stat-label', s.label));
            const delta = statDeltaFromChange(s.key, periodRow);
            const deltaEl = el('div', `work-delta ${delta.cls}`, delta.text);
            item.appendChild(deltaEl);
            grid.appendChild(item);
        });
        card.appendChild(grid);
        return card;
    }

    function statDeltaFromChange(key, row) {
        if (!row) return { text: 'no previous period', cls: 'work-delta-none' };
        const change = row.change;
        if (!change) return { text: 'no previous period', cls: 'work-delta-none' };
        if (key === 'lines') {
            // lines change is lines_added + lines_removed delta combined? change has lines_added and lines_removed separately.
            const da = change.lines_added;
            const dr = change.lines_removed;
            if (da === null || da === undefined || dr === null || dr === undefined) {
                // try to compute from totals if possible
                if (da === null && dr === null) return { text: 'no previous period', cls: 'work-delta-none' };
            }
            if ((da === null || da === undefined) && (dr === null || dr === undefined)) {
                return { text: 'no previous period', cls: 'work-delta-none' };
            }
            const total = (Number(da) || 0) + (Number(dr) || 0);
            return fmtDelta(total);
        }
        if (key === 'hours') {
            const sec = change.model_work_seconds;
            if (sec === null || sec === undefined) return { text: 'no previous period', cls: 'work-delta-none' };
            const n = Number(sec);
            if (!Number.isFinite(n)) return { text: 'no previous period', cls: 'work-delta-none' };
            if (n === 0) return { text: 'same as before', cls: 'work-delta-flat' };
            const label = fmtHours(Math.abs(n));
            if (n > 0) return { text: `+${label} vs before`, cls: 'work-delta-up' };
            return { text: `-${label} vs before`, cls: 'work-delta-down' };
        }
        const field = key === 'features' ? 'features_finished' : 'jobs_finished';
        const v = change[field];
        if (v === null || v === undefined) return { text: 'no previous period', cls: 'work-delta-none' };
        return fmtDelta(Number(v));
    }

    function renderError(message, onRetry) {
        const box = el('div', 'work-error');
        box.appendChild(el('p', 'work-error-text', message || 'Could not load this.'));
        const btn = el('button', 'btn btn-secondary work-retry', 'Try again');
        btn.type = 'button';
        btn.addEventListener('click', onRetry);
        box.appendChild(btn);
        return box;
    }

    function renderControls(container) {
        const wrap = el('div', 'work-controls');
        const left = el('div', 'work-controls-left');

        const switchWrap = el('div', 'work-switch');
        switchWrap.setAttribute('role', 'group');
        switchWrap.setAttribute('aria-label', 'Time period');
        PERIODS.forEach((p) => {
            const btn = el('button', `work-switch-btn${state.by === p.id ? ' is-active' : ''}`, p.label);
            btn.type = 'button';
            btn.setAttribute('aria-pressed', state.by === p.id ? 'true' : 'false');
            btn.addEventListener('click', () => {
                if (state.by === p.id) return;
                state.by = p.id;
                state.selectedBar = -1;
                writeHash();
                refreshRangeAndFinished(container);
                renderPage(container);
            });
            switchWrap.appendChild(btn);
        });
        left.appendChild(switchWrap);

        const filterWrap = el('label', 'work-filter');
        filterWrap.appendChild(el('span', 'work-filter-label', 'Project'));
        const select = el('select', 'work-select');
        select.setAttribute('aria-label', 'Filter by project');
        const allOpt = el('option', '', 'All projects');
        allOpt.value = '';
        select.appendChild(allOpt);
        const projects = state.projects || [];
        projects.forEach((name) => {
            const opt = el('option', '', name);
            opt.value = name;
            if (name === state.project) opt.selected = true;
            select.appendChild(opt);
        });
        if (state.project && !projects.includes(state.project)) {
            const opt = el('option', '', state.project);
            opt.value = state.project;
            opt.selected = true;
            select.appendChild(opt);
        }
        select.addEventListener('change', () => {
            state.project = select.value;
            state.selectedBar = -1;
            writeHash();
            refreshRangeAndFinished(container);
            renderPage(container);
        });
        filterWrap.appendChild(select);
        left.appendChild(filterWrap);
        wrap.appendChild(left);

        const right = el('div', 'work-controls-right');
        const viewSwitch = el('div', 'work-switch');
        viewSwitch.setAttribute('role', 'group');
        viewSwitch.setAttribute('aria-label', 'Chart view');
        [{ id: 'chart', label: 'Chart' }, { id: 'table', label: 'Table' }].forEach((v) => {
            const btn = el('button', `work-switch-btn${state.view === v.id ? ' is-active' : ''}`, v.label);
            btn.type = 'button';
            btn.setAttribute('aria-pressed', state.view === v.id ? 'true' : 'false');
            btn.addEventListener('click', () => {
                if (state.view === v.id) return;
                state.view = v.id;
                writeHash();
                renderPage(container);
            });
            viewSwitch.appendChild(btn);
        });
        right.appendChild(viewSwitch);

        const exportBtn = el('button', 'btn btn-secondary work-export-btn', 'Save table as CSV');
        exportBtn.type = 'button';
        exportBtn.addEventListener('click', () => exportCsv());
        right.appendChild(exportBtn);
        wrap.appendChild(right);
        return wrap;
    }

    function maxFeatures(periods) {
        let max = 0;
        periods.forEach((p) => {
            const v = Number(p.features_finished) || 0;
            if (v > max) max = v;
        });
        return max;
    }

    function renderChart(container) {
        const wrap = el('div', 'work-chart-card');
        wrap.appendChild(el('div', 'work-section-title', 'Finished features'));
        if (state.rangeError) {
            wrap.appendChild(renderError(state.rangeError, () => {
                state.rangeError = '';
                refreshRangeAndFinished(container);
            }));
            return wrap;
        }
        const range = state.range;
        const periods = (range && range.periods) || [];
        if (!range) {
            wrap.appendChild(el('div', 'work-muted', 'Loading chart...'));
            return wrap;
        }
        if (periods.length === 0) {
            wrap.appendChild(el('p', 'work-empty', 'No periods to show for this range.'));
            return wrap;
        }
        const hasAny = periods.some((p) => (Number(p.features_finished) || 0) > 0 || (Number(p.jobs_finished) || 0) > 0);
        if (!hasAny) {
            wrap.appendChild(el('p', 'work-empty', 'No finished features in this period.'));
        }

        if (state.view === 'table') {
            wrap.appendChild(renderChartTable(periods));
            return wrap;
        }

        const chart = el('div', 'work-chart');
        chart.setAttribute('role', 'listbox');
        chart.setAttribute('aria-label', 'Finished features by period');
        chart.tabIndex = 0;

        const max = Math.max(maxFeatures(periods), 1);
        const bars = el('div', 'work-bars');
        periods.forEach((p, idx) => {
            const value = Number(p.features_finished) || 0;
            const pct = Math.max((value / max) * 100, value > 0 ? 4 : 0);
            const barWrap = el('button', 'work-bar-wrap');
            barWrap.type = 'button';
            barWrap.setAttribute('role', 'option');
            barWrap.setAttribute('aria-selected', state.selectedBar === idx ? 'true' : 'false');
            barWrap.tabIndex = state.selectedBar === idx ? 0 : -1;
            barWrap.dataset.index = String(idx);
            const label = p.label || p.period_start || '';
            barWrap.setAttribute('aria-label', `${label}: ${value} finished feature${value === 1 ? '' : 's'}`);
            barWrap.title = `${label}: ${value}`;

            const tooltip = el('div', 'work-tooltip');
            tooltip.setAttribute('aria-hidden', 'true');
            tooltip.appendChild(el('div', 'work-tooltip-label', label));
            tooltip.appendChild(el('div', 'work-tooltip-value', `${value} finished feature${value === 1 ? '' : 's'}`));
            const jobs = Number(p.jobs_finished) || 0;
            tooltip.appendChild(el('div', 'work-tooltip-sub', `${jobs} job${jobs === 1 ? '' : 's'}`));
            barWrap.appendChild(tooltip);

            const barArea = el('div', 'work-bar-area');
            const bar = el('div', 'work-bar');
            bar.style.setProperty('--h', `${pct}%`);
            if (value === 0) bar.classList.add('is-zero');
            barArea.appendChild(bar);
            barWrap.appendChild(barArea);

            const tick = el('div', 'work-bar-tick', shortLabel(p, state.by));
            barWrap.appendChild(tick);
            const val = el('div', 'work-bar-value', String(value));
            barWrap.appendChild(val);

            barWrap.addEventListener('mouseenter', () => showTooltip(barWrap));
            barWrap.addEventListener('mouseleave', () => hideTooltip(barWrap));
            barWrap.addEventListener('focus', () => { state.selectedBar = idx; showTooltip(barWrap); syncBarSelection(bars); });
            barWrap.addEventListener('blur', () => hideTooltip(barWrap));
            barWrap.addEventListener('click', () => {
                state.selectedBar = idx;
                focusBar(bars, idx);
                syncBarSelection(bars);
            });
            barWrap.addEventListener('keydown', (e) => handleBarKey(e, bars, periods.length));

            bars.appendChild(barWrap);
        });

        chart.appendChild(bars);
        chart.addEventListener('keydown', (e) => {
            if (e.target === chart) {
                if (e.key === 'ArrowRight' || e.key === 'ArrowLeft' || e.key === 'Home' || e.key === 'End') {
                    e.preventDefault();
                    const next = e.key === 'Home' ? 0 : e.key === 'End' ? periods.length - 1 : Math.max(0, Math.min(periods.length - 1, (state.selectedBar < 0 ? 0 : state.selectedBar) + (e.key === 'ArrowRight' ? 1 : -1)));
                    state.selectedBar = next;
                    focusBar(bars, next);
                    syncBarSelection(bars);
                }
            }
        });
        wrap.appendChild(chart);
        wrap.appendChild(el('p', 'work-chart-hint', 'Use arrow keys to move between bars. Hover or focus to see details.'));
        return wrap;
    }

    function showTooltip(barWrap) {
        const tip = barWrap.querySelector('.work-tooltip');
        if (tip) tip.classList.add('is-visible');
    }
    function hideTooltip(barWrap) {
        const tip = barWrap.querySelector('.work-tooltip');
        if (tip) tip.classList.remove('is-visible');
    }
    function syncBarSelection(bars) {
        bars.querySelectorAll('.work-bar-wrap').forEach((node) => {
            const idx = Number(node.dataset.index);
            const selected = idx === state.selectedBar;
            node.setAttribute('aria-selected', selected ? 'true' : 'false');
            node.tabIndex = selected ? 0 : -1;
        });
    }
    function focusBar(bars, idx) {
        const node = bars.querySelector(`.work-bar-wrap[data-index="${idx}"]`);
        if (node) node.focus();
    }
    function handleBarKey(e, bars, count) {
        if (!['ArrowRight', 'ArrowLeft', 'Home', 'End'].includes(e.key)) return;
        e.preventDefault();
        let next = state.selectedBar < 0 ? 0 : state.selectedBar;
        if (e.key === 'ArrowRight') next = Math.min(count - 1, next + 1);
        if (e.key === 'ArrowLeft') next = Math.max(0, next - 1);
        if (e.key === 'Home') next = 0;
        if (e.key === 'End') next = count - 1;
        state.selectedBar = next;
        focusBar(bars, next);
        syncBarSelection(bars);
    }

    function shortLabel(period, by) {
        const label = period.label || '';
        if (by === 'hour') {
            // "2026-12-24 14:00" -> "14:00"
            const m = label.match(/(\d{2}:\d{2})/);
            return m ? m[1] : label.slice(-5);
        }
        if (by === 'day') {
            // "2026-12-24" -> "Dec 24"
            const d = new Date((period.period_start || '') + '');
            if (!Number.isNaN(d.getTime())) {
                return d.toLocaleDateString([], { month: 'short', day: 'numeric' });
            }
            return label.slice(5);
        }
        // "week of 2026-12-22" -> "Dec 22"
        const m = label.match(/(\d{4}-\d{2}-\d{2})/);
        if (m) {
            const d = new Date(m[1] + 'T00:00:00Z');
            if (!Number.isNaN(d.getTime())) return d.toLocaleDateString([], { month: 'short', day: 'numeric', timeZone: 'UTC' });
        }
        return label.replace('week of ', '');
    }

    function renderChartTable(periods) {
        const tableWrap = el('div', 'work-table-wrap');
        const table = el('table', 'work-table');
        const thead = el('thead');
        const headRow = el('tr');
        ['Period', 'Finished features', 'Jobs finished', 'Lines', 'Model hours'].forEach((h) => {
            const th = el('th', '', h);
            th.scope = 'col';
            headRow.appendChild(th);
        });
        thead.appendChild(headRow);
        table.appendChild(thead);
        const tbody = el('tbody');
        periods.forEach((p) => {
            const tr = el('tr');
            const label = p.label || p.period_start || 'unknown';
            const cells = [
                label,
                fmtNumber(p.features_finished),
                fmtNumber(p.jobs_finished),
                linesDisplay(p),
                fmtHours(p.model_work_seconds),
            ];
            cells.forEach((c) => tr.appendChild(el('td', '', c)));
            tbody.appendChild(tr);
        });
        table.appendChild(tbody);
        tableWrap.appendChild(table);
        return tableWrap;
    }

    function verdictLabel(decision) {
        const map = {
            accepted: 'Accepted',
            accepted_with_fixes: 'Accepted with fixes',
            committed_and_pushed: 'Committed and pushed',
            rejected: 'Rejected',
        };
        return map[decision] || (decision ? String(decision).replace(/_/g, ' ') : 'unknown');
    }

    function renderFinishedList(container) {
        const wrap = el('div', 'work-finished-card');
        const head = el('div', 'work-finished-head');
        head.appendChild(el('div', 'work-section-title', 'Finished features'));
        wrap.appendChild(head);

        if (state.finishedError) {
            wrap.appendChild(renderError(state.finishedError, () => {
                state.finishedError = '';
                refreshRangeAndFinished(container);
            }));
            return wrap;
        }
        const data = state.finished;
        if (!data) {
            wrap.appendChild(el('div', 'work-muted', 'Loading finished features...'));
            return wrap;
        }
        const items = data.finished || [];
        if (items.length === 0) {
            wrap.appendChild(el('p', 'work-empty', 'No finished features in this period.'));
            return wrap;
        }

        const list = el('div', 'work-list');
        list.setAttribute('role', 'list');
        items.forEach((item) => {
            list.appendChild(renderFinishedItem(item));
        });
        wrap.appendChild(list);
        return wrap;
    }

    function renderFinishedItem(item) {
        const row = el('article', 'work-item');
        row.setAttribute('role', 'listitem');

        const main = el('div', 'work-item-main');
        const title = el('h3', 'work-item-title', item.title || 'Untitled feature');
        main.appendChild(title);

        const meta = el('div', 'work-item-meta');
        meta.appendChild(metaChip('Project', item.project || 'unknown'));
        meta.appendChild(metaChip('When', fmtWhen(item.finished_at)));
        meta.appendChild(metaChip('How long', fmtDuration(item.duration_seconds)));
        meta.appendChild(metaChip('Rounds', item.rounds === null || item.rounds === undefined ? 'unknown' : fmtNumber(item.rounds)));
        if (item.pr_url) {
            const pr = el('span', 'work-meta');
            pr.appendChild(el('span', 'work-meta-label', 'Pull request'));
            const link = el('a', 'work-pr-link', prLabel(item.pr_url));
            link.href = item.pr_url;
            link.target = '_blank';
            link.rel = 'noopener noreferrer';
            pr.appendChild(link);
            meta.appendChild(pr);
        }
        main.appendChild(meta);

        const verdict = el('div', 'work-verdict');
        const verdictName = el('span', 'work-verdict-label', verdictLabel(item.decision));
        verdict.appendChild(verdictName);
        const note = (item.verdict_note || '').trim();
        if (note) {
            verdict.appendChild(el('span', 'work-verdict-sep', ' '));
            const noteWrap = el('span', 'work-verdict-note');
            const noteText = el('span', 'work-verdict-text', note);
            noteWrap.appendChild(noteText);
            verdict.appendChild(noteWrap);
            // Read more toggle for long notes (more than ~120 chars or contains line breaks)
            if (note.length > 120 || note.includes('\n')) {
                noteText.classList.add('is-collapsed');
                const more = el('button', 'work-read-more', 'Read more');
                more.type = 'button';
                more.setAttribute('aria-expanded', 'false');
                more.addEventListener('click', () => {
                    const expanded = more.getAttribute('aria-expanded') === 'true';
                    more.setAttribute('aria-expanded', expanded ? 'false' : 'true');
                    more.textContent = expanded ? 'Read more' : 'Show less';
                    noteText.classList.toggle('is-collapsed', expanded);
                });
                verdict.appendChild(more);
            }
        }
        main.appendChild(verdict);
        row.appendChild(main);
        return row;
    }

    function prLabel(url) {
        const m = String(url).match(/\/pull\/(\d+)/);
        return m ? `PR #${m[1]}` : 'Pull request';
    }

    function metaChip(label, value) {
        const wrap = el('span', 'work-meta');
        wrap.appendChild(el('span', 'work-meta-label', label));
        wrap.appendChild(el('span', 'work-meta-value', value));
        return wrap;
    }

    function csvEscape(value) {
        const s = value === null || value === undefined ? '' : String(value);
        if (/[",\n\r]/.test(s)) return '"' + s.replace(/"/g, '""') + '"';
        return s;
    }

    function exportCsv() {
        const items = (state.finished && state.finished.finished) || [];
        const header = ['Title', 'Project', 'Finished at', 'How long (seconds)', 'Rounds', 'Verdict', 'Verdict note', 'Pull request'];
        const rows = items.map((item) => [
            item.title || 'Untitled feature',
            item.project || 'unknown',
            item.finished_at || '',
            item.duration_seconds === null || item.duration_seconds === undefined ? 'unknown' : String(item.duration_seconds),
            item.rounds === null || item.rounds === undefined ? 'unknown' : String(item.rounds),
            verdictLabel(item.decision),
            item.verdict_note || '',
            item.pr_url || '',
        ]);
        const lines = [header, ...rows].map((row) => row.map(csvEscape).join(','));
        const blob = new Blob([lines.join('\n') + '\n'], { type: 'text/csv;charset=utf-8;' });
        const url = URL.createObjectURL(blob);
        const a = document.createElement('a');
        const stamp = new Date().toISOString().slice(0, 10);
        a.href = url;
        a.download = `work-done-${stamp}.csv`;
        document.body.appendChild(a);
        a.click();
        document.body.removeChild(a);
        URL.revokeObjectURL(url);
    }

    let loadToken = 0;

    async function refresh(container) {
        const token = ++loadToken;
        state.loading = true;
        state.summaryError = '';
        state.rangeError = '';
        state.finishedError = '';
        renderPage(container);
        try {
            const [summary, range, finished] = await Promise.allSettled([
                loadSummary(),
                loadRange(),
                loadFinished(),
            ]);
            if (token !== loadToken) return;
            if (summary.status === 'fulfilled') {
                state.summary = summary.value;
                // merge projects from summary
                const projects = (summary.value && summary.value.today && summary.value.today.projects) || [];
                if (projects.length) state.projects = projects;
            } else {
                state.summaryError = summary.reason ? summary.reason.message : 'Could not load the summary.';
            }
            if (range.status === 'fulfilled') {
                state.range = range.value;
                const projects = (range.value && range.value.projects) || [];
                if (projects.length) state.projects = projects;
            } else {
                state.rangeError = range.reason ? range.reason.message : 'Could not load the chart.';
            }
            if (finished.status === 'fulfilled') {
                state.finished = finished.value;
            } else {
                state.finishedError = finished.reason ? finished.reason.message : 'Could not load finished features.';
            }
        } finally {
            if (token === loadToken) {
                state.loading = false;
                renderPage(container);
            }
        }
    }

    async function refreshRangeAndFinished(container) {
        const token = ++loadToken;
        state.loading = true;
        state.rangeError = '';
        state.finishedError = '';
        renderPage(container);
        try {
            const [range, finished] = await Promise.allSettled([
                loadRange(),
                loadFinished(),
            ]);
            if (token !== loadToken) return;
            if (range.status === 'fulfilled') {
                state.range = range.value;
                const projects = (range.value && range.value.projects) || [];
                if (projects.length) state.projects = projects;
            } else {
                state.rangeError = range.reason ? range.reason.message : 'Could not load the chart.';
            }
            if (finished.status === 'fulfilled') {
                state.finished = finished.value;
            } else {
                state.finishedError = finished.reason ? finished.reason.message : 'Could not load finished features.';
            }
        } finally {
            if (token === loadToken) {
                state.loading = false;
                renderPage(container);
            }
        }
    }

    function renderPage(container) {
        if (!container) return;
        clear(container);
        const page = el('div', 'work-page');

        page.appendChild(renderSummary(container));
        page.appendChild(renderControls(container));
        page.appendChild(renderChart(container));
        page.appendChild(renderFinishedList(container));

        container.appendChild(page);
    }

    function show(container) {
        if (!container) return;
        readHash();
        writeHash();
        // If we already have data, just re-render; otherwise load.
        if (state.summary || state.range || state.finished) {
            renderPage(container);
            // But refresh if project/by may have changed via hash
            refreshRangeAndFinished(container);
        } else {
            refresh(container);
        }
    }

    function load(container) {
        if (!container) return;
        readHash();
        writeHash();
        refresh(container);
    }

    window.addEventListener('hashchange', () => {
        if (!window.location.hash.startsWith('#work')) return;
        const panel = document.querySelector('[data-curator-panel="work"]');
        if (!panel) return;
        const before = `${state.by}|${state.project}|${state.view}`;
        readHash();
        const after = `${state.by}|${state.project}|${state.view}`;
        if (before !== after) {
            // If only view changed, just re-render.
            const beforeData = before.split('|');
            const afterData = after.split('|');
            const onlyView = beforeData[0] === afterData[0] && beforeData[1] === afterData[1] && beforeData[2] !== afterData[2];
            if (onlyView) {
                renderPage(panel);
            } else {
                refreshRangeAndFinished(panel);
            }
        }
    });

    window.CuratorWork = { load, show };
})();
