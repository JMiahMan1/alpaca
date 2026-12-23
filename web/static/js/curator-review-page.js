// Curator Code Review page - the one page that opens and works on its own.
// One document per screen: /curator/review/<job_id> shows one job,
// /curator/reviews lists every job waiting for a person.
(function () {
    'use strict';

    const D = window.curatorReviewDiff;
    const api = window.curatorReviewAPI;

    // Page state. Drafts and viewed marks live in localStorage per job and head.
    const state = {
        jobId: null,
        review: null,
        comments: [],
        headSha: null,
        drafts: new Map(),
        viewedFiles: new Set(),
        activePath: null,
        verdictKeys: {},
        editorKey: null,
        busy: false,
    };

    // ---- tiny DOM helpers (shared implementation lives in the diff module) --
    const el = D.createElement;
    const text = D.createText;

    function svg(paths, size) {
        const ns = 'http://www.w3.org/2000/svg';
        const s = document.createElementNS(ns, 'svg');
        s.setAttribute('viewBox', '0 0 24 24');
        s.setAttribute('width', size || 16);
        s.setAttribute('height', size || 16);
        s.setAttribute('fill', 'none');
        s.setAttribute('stroke', 'currentColor');
        s.setAttribute('stroke-width', '2');
        s.setAttribute('stroke-linecap', 'round');
        s.setAttribute('stroke-linejoin', 'round');
        s.setAttribute('aria-hidden', 'true');
        paths.forEach(d => {
            const p = document.createElementNS(ns, 'path');
            p.setAttribute('d', d);
            s.appendChild(p);
        });
        return s;
    }
    const ICON = {
        chat: ['M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z'],
        cols: ['M12 3v18', 'M3 5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2v14a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2z'],
        one: ['M4 6h16', 'M4 12h16', 'M4 18h16'],
        next: ['M5 12h14', 'M13 6l6 6-6 6'],
    };

    function $(id) { return document.getElementById(id); }

    // ---- persistence --------------------------------------------------------
    const draftsKey = () => `curator-drafts-${state.jobId}`;
    function loadDrafts() {
        state.drafts = new Map();
        try {
            const headKey = `curator-drafts-${state.jobId}-${state.headSha}`;
            const raw = localStorage.getItem(headKey) || localStorage.getItem(`curator-drafts-${state.jobId}`);
            if (raw) state.drafts = new Map(Object.entries(JSON.parse(raw)));
        } catch (_e) { state.drafts = new Map(); }
    }
    function saveDrafts() {
        try {
            localStorage.setItem(draftsKey(), JSON.stringify(Object.fromEntries(state.drafts)));
        } catch (_e) { /* private mode: drafts stay in memory */ }
    }
    function loadViewed() {
        try {
            const raw = localStorage.getItem(`curator-viewed-${state.headSha}`);
            if (raw) state.viewedFiles = new Set(JSON.parse(raw));
        } catch (_e) { state.viewedFiles = new Set(); }
    }
    function saveViewed() {
        if (!state.headSha) return;
        try { localStorage.setItem(`curator-viewed-${state.headSha}`, JSON.stringify([...state.viewedFiles])); }
        catch (_e) { /* ignore */ }
    }

    // ---- status + full-page states ------------------------------------------
    function setStatus(msg, kind) {
        const box = $('curator-review-status');
        if (!box) return;
        box.replaceChildren();
        if (!msg) { box.classList.add('d-none'); return; }
        box.className = `curator-review-status curator-status-${kind || 'info'}`;
        box.appendChild(text(msg));
        box.classList.remove('d-none');
    }

    function showPageState(kind, heading, detail, actions) {
        const content = $('curator-review-content');
        const loading = $('curator-review-loading');
        if (loading) loading.classList.add('d-none');
        if (!content) return;
        content.classList.remove('d-none');
        ['curator-review-header', 'curator-review-context', 'curator-review-main'].forEach(id => {
            const n = $(id); if (n) n.classList.add('d-none');
        });
        const box = el('div', `curator-review-state curator-state-${kind}`);
        box.appendChild(el('h2', 'curator-state-title', heading));
        if (detail) box.appendChild(el('p', 'curator-state-text', detail));
        if (actions && actions.length) {
            const row = el('div', 'curator-state-actions');
            actions.forEach(a => row.appendChild(a));
            box.appendChild(row);
        }
        content.replaceChildren(box);
    }

    function retryButton() {
        const btn = el('button', 'btn btn-primary', 'Try again', { attributes: { type: 'button' } });
        btn.onclick = () => loadReview();
        return btn;
    }
    function backLink(label) {
        return el('a', 'btn btn-secondary', label || 'Back to Curator', { attributes: { href: '/curator' } });
    }

    // ---- loading ------------------------------------------------------------
    function showLoading(on) {
        const sk = $('curator-review-loading');
        if (sk) sk.classList.toggle('d-none', !on);
    }

    // ---- data ---------------------------------------------------------------
    async function loadReview() {
        if (!state.jobId) return;
        showLoading(true);
        setStatus('');
        try {
            const [diff, comments] = await Promise.all([
                api.getJson(`jobs/${encodeURIComponent(state.jobId)}/diff`),
                api.getJson(`jobs/${encodeURIComponent(state.jobId)}/comments`),
            ]);
            // The /diff endpoint returns raw string lines ("+foo", "-bar"); parse
            // them into the structured format the renderer expects.
            if (diff.files) {
                diff.files.forEach(file => {
                    if (file.hunks) file.hunks = D.parseRawHunks(file.hunks);
                });
            }
            state.review = diff;
            state.headSha = diff.head_sha || null;
            state.comments = comments.comments || [];
            loadDrafts();
            loadViewed();
            renderPage();
        } catch (err) {
            handleLoadError(err);
        } finally {
            showLoading(false);
        }
    }

    function handleLoadError(err) {
        const status = err && err.status;
        if (status === 404) {
            showPageState('missing', 'No such job',
                'This review does not exist, or the job was removed. It may have finished under another link.',
                [backLink()]);
        } else if (status === 502 || status === 504 || status === 503 || !status) {
            showPageState('down', 'The Curator did not answer',
                'The Curator service is not reachable right now. Wait a moment, then try again.',
                [retryButton(), backLink()]);
        } else {
            showPageState('error', 'The review could not be opened',
                (err && err.message) || 'Something went wrong loading this review.',
                [retryButton(), backLink()]);
        }
    }

    // ---- render -------------------------------------------------------------
    function renderPage() {
        const content = $('curator-review-content');
        if (content) content.classList.remove('d-none');
        showLoading(false);
        renderHeader();
        renderContext();
        renderFiles();
        renderDiff();
        renderVerdictBar();
    }

    function renderHeader() {
        const r = state.review || {};
        const titleText = (r.title || '').trim() || 'Code review';
        const title = $('curator-review-title');
        if (title) {
            title.textContent = titleText;
            // Add "More" toggle on narrow viewports (390px)
            if (window.innerWidth <= 390) {
                title.classList.add('wrap-on-mobile');
                // Check if there's already a "More" element
                let moreBtn = document.querySelector('.curator-review-title-more');
                if (!moreBtn) {
                    moreBtn = el('span', 'curator-review-title-more', 'More');
                    moreBtn.onclick = () => {
                        title.classList.toggle('full-title');
                        moreBtn.textContent = title.classList.contains('full-title') ? 'Less' : 'More';
                    };
                    title.appendChild(moreBtn);
                }
            } else {
                title.classList.remove('wrap-on-mobile');
                const existing = document.querySelector('.curator-review-title-more');
                if (existing) existing.remove();
            }
        }
        document.title = `${titleText} - Alpaca Curator`;
    }

    // One highlighted line with the question; behind "More": why a person,
    // brief, size, job number.
    function renderContext() {
        const box = $('curator-review-context');
        if (!box) return;
        const r = state.review || {};
        const facts = r.review || {};
        const totals = r.totals || {};
        box.replaceChildren();
        box.classList.remove('d-none');

        if (facts.question) {
            box.appendChild(el('p', 'curator-review-question', facts.question));
        }

        const rows = [];
        if (facts.why) rows.push(['Why a person', facts.why]);
        if (r.brief) rows.push(['Brief', r.brief]);
        const count = totals.files || 0;
        rows.push(['Size', `${totals.additions || 0} lines added, ${totals.deletions || 0} removed in ${count} file${count === 1 ? '' : 's'}`]);
        rows.push(['Job', state.jobId]);

        const details = document.createElement('details');
        details.className = 'curator-review-more';
        const summary = el('summary', 'curator-review-more-summary');
        summary.appendChild(text('More'));
        const body = el('div', 'curator-review-more-body');
        rows.forEach(([label, value]) => {
            const row = el('div', 'curator-review-more-row');
            row.appendChild(el('span', 'curator-review-more-label', label));
            row.appendChild(el('span', 'curator-review-more-value', String(value)));
            body.appendChild(row);
        });
        details.append(summary, body);
        box.appendChild(details);
    }

    // ---- files --------------------------------------------------------------
    function fileRow(file, forSheet) {
        const li = el('li', 'curator-file-list-item');
        li.dataset.file = file.path;
        li.setAttribute('role', 'button');
        li.tabIndex = 0;
        li.setAttribute('aria-label', `Show ${file.path}`);
        const badge = el('span', `curator-pill curator-diff-status-${file.status}`, file.status);
        const name = el('code', null, file.path);
        const stats = el('span', 'curator-muted', `+${file.additions || 0} -${file.deletions || 0}`);
        li.append(badge, name, stats);
        const activate = () => {
            state.activePath = file.path;
            document.querySelectorAll('.curator-file-list-item').forEach(n => n.classList.toggle('active', n.dataset.file === file.path));
            if (forSheet) closeFilesSheet();
            const target = document.querySelector(`.curator-diff-file[data-file="${CSS.escape(file.path)}"]`);
            if (target) target.scrollIntoView({ behavior: 'smooth', block: 'start' });
        };
        li.onclick = activate;
        li.onkeydown = (e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); activate(); } };
        return li;
    }

    function renderFiles() {
        const files = (state.review && state.review.files) || [];
        const lists = [$('curator-file-list'), $('curator-file-list-sheet')];
        lists.forEach(list => {
            if (!list) return;
            list.replaceChildren();
            files.forEach(f => list.appendChild(fileRow(f, list === lists[1])));
        });
        const count = $('curator-file-count');
        if (count) count.textContent = String(files.length);
        const sheetCount = $('curator-files-sheet-count');
        if (sheetCount) sheetCount.textContent = `${files.length} file${files.length === 1 ? '' : 's'}`;

        // Phone and tablet: the list hides behind a button that opens a sheet.
        const compact = window.innerWidth < 1024;
        const aside = $('curator-review-files');
        const trigger = $('curator-files-sheet-trigger');
        if (aside) aside.classList.toggle('d-none', compact);
        if (trigger) trigger.classList.toggle('d-none', !compact);
        if (state.activePath) {
            document.querySelectorAll('.curator-file-list-item').forEach(n => n.classList.toggle('active', n.dataset.file === state.activePath));
        }
    }

    function closeFilesSheet() {
        const sheet = $('curator-files-sheet');
        if (sheet && sheet.open) sheet.close();
    }

    function wireFilesChrome() {
        const trigger = $('curator-files-sheet-trigger');
        const sheet = $('curator-files-sheet');
        if (trigger && sheet) {
            trigger.onclick = () => { if (sheet.open) sheet.close(); else sheet.showModal(); };
        }
        const closeBtn = document.querySelector('.curator-files-sheet-close');
        if (closeBtn && sheet) closeBtn.onclick = () => sheet.close();
        // Clicking a file in the sheet closes it (handled in fileRow via closeFilesSheet).
        document.querySelectorAll('.curator-file-search').forEach(input => {
            input.oninput = () => {
                const q = input.value.toLowerCase();
                document.querySelectorAll('.curator-file-list-item').forEach(item => {
                    item.style.display = (item.dataset.file || '').toLowerCase().includes(q) ? '' : 'none';
                });
            };
        });
    }

    // ---- diff ---------------------------------------------------------------
    function renderDiff() {
        const box = $('curator-review-diff');
        if (!box) return;
        box.replaceChildren();
        const files = (state.review && state.review.files) || [];

        // Side by side is a choice above the diff; one column below 1024 px.
        let layout = 'one';
        try { layout = localStorage.getItem('curator-diff-layout') || 'one'; } catch (_e) { /* */ }
        const toggleRow = el('div', 'curator-diff-layout-toggle');
        toggleRow.setAttribute('role', 'group');
        toggleRow.setAttribute('aria-label', 'Code layout');
        const oneBtn = el('button', 'curator-layout-btn', 'One column', { attributes: { type: 'button' } });
        const splitBtn = el('button', 'curator-layout-btn', 'Side by side', { attributes: { type: 'button' } });
        const paint = () => {
            oneBtn.setAttribute('aria-pressed', String(layout === 'one'));
            splitBtn.setAttribute('aria-pressed', String(layout === 'split'));
            oneBtn.classList.toggle('active', layout === 'one');
            splitBtn.classList.toggle('active', layout === 'split');
            box.classList.toggle('curator-diff-split', layout === 'split');
        };
        oneBtn.onclick = () => { layout = 'one'; try { localStorage.setItem('curator-diff-layout', layout); } catch (_e) { } paint(); };
        splitBtn.onclick = () => { layout = 'split'; try { localStorage.setItem('curator-diff-layout', layout); } catch (_e) { } paint(); };
        toggleRow.append(el('span', 'curator-diff-layout-label', 'Layout:'), oneBtn, splitBtn);
        paint();
        box.appendChild(toggleRow);

        if (!files.length) {
            box.appendChild(el('div', 'curator-empty', 'Nothing changed in this job. The Curator produced no code changes to look at.'));
            return;
        }

        const byLocation = {};
        state.comments.forEach(c => {
            if (c.path && c.line) {
                const key = `${c.path}:${c.side}:${c.line}`;
                (byLocation[key] = byLocation[key] || []).push(c);
            }
        });

        files.forEach(file => {
            const fileEl = D.createFileDiffElement(file, byLocation, state.headSha, state.viewedFiles, state, {
                onComment: openCommentThread,
                onToggleViewed: toggleViewed,
            });
            box.appendChild(fileEl);
        });

        if (state.activePath) {
            const target = box.querySelector(`.curator-diff-file[data-file="${CSS.escape(state.activePath)}"]`);
            if (target) {
                document.querySelectorAll('.curator-file-list-item').forEach(n => n.classList.toggle('active', n.dataset.file === state.activePath));
            }
        }
    }

    function toggleViewed(path) {
        const key = `${state.headSha}:${path}`;
        if (state.viewedFiles.has(key)) state.viewedFiles.delete(key);
        else state.viewedFiles.add(key);
        saveViewed();
        document.querySelectorAll(`.curator-view-toggle[data-file="${CSS.escape(path)}"]`).forEach(btn => {
            const on = state.viewedFiles.has(key);
            btn.classList.toggle('viewed', on);
            btn.textContent = on ? 'Viewed' : 'Mark viewed';
        });
    }

    function openCommentThread(lineKey, opener) {
        const thread = document.querySelector(`.curator-comment-thread[data-line-key="${CSS.escape(lineKey)}"]`);
        if (!thread) return;
        const open = thread.classList.contains('d-none');
        thread.classList.toggle('d-none', !open);
        if (open) {
            const ta = thread.querySelector('.curator-comment-input');
            if (ta) ta.focus();
        }
        if (opener) opener.setAttribute('aria-expanded', String(open));
    }

    // ---- verdict bar --------------------------------------------------------
    // What to say when there is nothing to decide, or null when a person can.
    function settledText(facts) {
        if (facts.can_decide) return null;
        const by = facts.decided_by ? ` by ${facts.decided_by}` : '';
        const when = facts.decided_at ? `, ${relTime(facts.decided_at)}` : '';
        if (facts.state === 'rejected') return `Disapproved${by}${when}.`;
        if (facts.state === 'done') return facts.decision === 'accepted_with_fixes' ? `Approved with fixes${by}${when}.` : `Approved${by}${when}.`;
        if (facts.state === 'cancelled') return 'This job was cancelled.';
        if (facts.state === 'failed') return 'This job failed. There is nothing to decide.';
        return 'The AI is working on this job. You can look; the choices appear when it finishes.';
    }

    function renderVerdictBar() {
        const bar = $('curator-review-verdict-bar');
        if (!bar) return;
        bar.replaceChildren();
        const r = state.review || {};
        const facts = r.review || {};
        const settled = settledText(facts);
        if (settled) {
            const wrap = el('div', 'curator-verdict-decided');
            wrap.appendChild(el('p', 'curator-verdict-decided-text', settled));
            if (facts.note && ['rejected', 'done'].includes(facts.state)) {
                wrap.appendChild(el('p', 'curator-verdict-decided-note', facts.note));
            }
            nextJobLink().then(link => { if (link) wrap.appendChild(link); });
            bar.appendChild(wrap);
            return;
        }

        const actions = el('div', 'curator-review-verdict-actions');
        const approve = el('button', 'btn btn-primary curator-verdict-main', 'Approve', { attributes: { type: 'button', 'data-verdict': 'approve' } });
        const mine = el('button', 'btn btn-secondary', 'Change the code myself', { attributes: { type: 'button', 'data-verdict': 'change_myself' } });
        const back = el('button', 'btn btn-secondary', 'Send back to AI', { attributes: { type: 'button', 'data-verdict': 'send_back' } });
        const no = el('button', 'btn btn-danger', 'Disapprove', { attributes: { type: 'button', 'data-verdict': 'disapprove' } });
        [approve, mine, back, no].forEach(b => { b.disabled = state.busy; });
        actions.append(approve, mine, back, no);
        bar.appendChild(actions);

        approve.onclick = () => confirmVerdict('approve');
        back.onclick = () => confirmVerdict('send_back');
        no.onclick = () => confirmVerdict('disapprove');
        mine.onclick = () => { window.curatorReviewEditor.openEditor(state); };
    }

    // Link to the next job waiting for review, so a person can move on.
    async function nextJobLink() {
        try {
            const data = await api.getJson('reviews?state=waiting');
            const next = (data.reviews || []).find(rv => rv.job_id !== state.jobId);
            if (!next) return null;
            const link = el('a', 'curator-next-link', 'Go to the next job waiting for review', { attributes: { href: `/curator/review/${next.job_id}` } });
            const label = (next.title || '').trim();
            if (label) link.title = label;
            const icon = svg(ICON.next, 14);
            link.prepend(icon);
            return link;
        } catch (_e) { return null; }
    }

    // ---- verdict confirmation ----------------------------------------------
    function confirmVerdict(verdict) {
        const dlg = $('curator-verdict-dialog');
        if (!dlg) { submitVerdict(verdict, ''); return; }
        const title = $('curator-verdict-title');
        const msgEl = dlg.querySelector('.curator-verdict-message');
        const inputWrap = dlg.querySelector('.curator-verdict-input-wrapper');
        const label = dlg.querySelector('.curator-verdict-input-label');
        const ta = dlg.querySelector('.curator-verdict-input');
        const confirmBtn = dlg.querySelector('.curator-verdict-confirm');
        const cancelBtn = dlg.querySelector('.curator-verdict-cancel');

        if (verdict === 'approve') {
            title.textContent = 'Approve this change?';
            msgEl.textContent = 'This tells the Curator you are happy with the change. It does not merge or deploy anything.';
        } else if (verdict === 'send_back') {
            title.textContent = 'Send back to the AI?';
            msgEl.textContent = 'Your open comments go with it, plus anything you add here.';
        } else {
            title.textContent = 'Disapprove this change?';
            msgEl.textContent = 'A short reason is needed so the problem is clear.';
        }

        // Send back shows the open comments above the text field.
        const existing = dlg.querySelector('.curator-verdict-comments');
        if (existing) existing.remove();
        if (verdict === 'send_back') {
            const open = state.comments.filter(c => !c.resolved);
            const listBlock = el('div', 'curator-verdict-comments');
            listBlock.appendChild(el('span', 'curator-verdict-comments-title', open.length ? `Open comments going with it (${open.length})` : 'No open comments yet. Add one on a code line, or write the fix here.'));
            open.slice(0, 8).forEach(c => {
                const row = el('div', 'curator-verdict-comment');
                const where = c.path ? `${c.path}${c.line ? ':' + c.line : ''}` : 'general';
                row.appendChild(el('span', 'curator-verdict-comment-where', where));
                row.appendChild(el('span', 'curator-verdict-comment-body', c.body || ''));
                listBlock.appendChild(row);
            });
            if (inputWrap && inputWrap.parentNode) inputWrap.parentNode.insertBefore(listBlock, inputWrap);
        }

        if (inputWrap && label && ta) {
            inputWrap.classList.remove('d-none');
            label.textContent = verdict === 'disapprove' ? 'Reason (needed)' : 'Anything to add (optional)';
            ta.value = '';
            ta.removeAttribute('aria-invalid');
            ta.setAttribute('aria-label', label.textContent);
        }
        confirmBtn.textContent = verdict === 'approve' ? 'Approve' : (verdict === 'send_back' ? 'Send back' : 'Disapprove');

        cancelBtn.onclick = () => dlg.close();
        confirmBtn.onclick = () => {
            const value = ta ? ta.value.trim() : '';
            if (verdict === 'disapprove' && !value) {
                if (ta) { ta.setAttribute('aria-invalid', 'true'); ta.focus(); }
                return;
            }
            dlg.close();
            submitVerdict(verdict, value);
        };
        dlg.showModal();
        if (ta && verdict !== 'approve') ta.focus();
    }

    async function submitVerdict(verdict, body) {
        state.busy = true;
        renderVerdictBar();
        setStatus(`Sending your ${verdict === 'send_back' ? 'send back' : verdict}...`, 'info');
        if (!state.verdictKeys[verdict]) {
            state.verdictKeys[verdict] = `${state.jobId}-${verdict}-${crypto.randomUUID()}`;
        }
        try {
            await api.postJson(`jobs/${encodeURIComponent(state.jobId)}/verdict`, {
                verdict,
                body: body || '',
                head_sha: state.headSha,
                idempotency_key: state.verdictKeys[verdict],
            });
            delete state.verdictKeys[verdict];
            try { localStorage.removeItem(draftsKey()); } catch (_e) { /* */ }
            state.drafts.clear();
            await afterVerdict(verdict);
        } catch (err) {
            if (err && err.status === 409) {
                setStatus('The code changed while you were deciding. Showing the new version - your comments and drafts are kept.', 'warn');
                await loadReview();
            } else {
                setStatus(`That did not go through: ${(err && err.message) || 'unknown error'}`, 'error');
            }
        } finally {
            state.busy = false;
            if (state.review) renderVerdictBar();
        }
    }

    async function afterVerdict(verdict) {
        const words = { approve: 'Approved.', send_back: 'Sent back to the AI with your comments.', disapprove: 'Disapproved. The Curator has your reason.' };
        const content = $('curator-review-content');
        const bar = $('curator-review-verdict-bar');
        const box = el('div', 'curator-review-state curator-state-done');
        box.appendChild(el('h2', 'curator-state-title', words[verdict] || 'Your decision is saved.'));
        box.appendChild(el('p', 'curator-state-text', 'You can stay here, or move on to the next job waiting for review.'));
        const row = el('div', 'curator-state-actions');
        row.appendChild(backLink('Back to Curator'));
        const next = await nextJobLink();
        if (next) { next.classList.add('btn'); next.classList.add('btn-primary'); row.appendChild(next); }
        box.appendChild(row);
        if (bar) bar.replaceChildren();
        if (content) content.prepend(box);
        box.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
    }

    // ---- boot ----------------------------------------------------------------
    function boot() {
        wireFilesChrome();
        const m = window.location.pathname.match(/^\/curator\/review\/([^/]+)$/);
        if (m) {
            state.jobId = decodeURIComponent(m[1]);
            loadReview();
        } else {
            showReviewsList();
        }
    }

    // /curator/reviews: every job waiting for a person, each a link.
    async function showReviewsList() {
        document.title = 'Waiting for your review - Alpaca Curator';
        const content = $('curator-review-content');
        const loading = $('curator-review-loading');
        if (loading) loading.classList.add('d-none');
        if (!content) return;
        content.classList.remove('d-none');
        const header = document.querySelector('.curator-review-header');
        if (header) header.classList.add('d-none');

        let reviews = [];
        let failed = false;
        try {
            const data = await api.getJson('reviews?state=waiting');
            reviews = data.reviews || [];
        } catch (_e) { failed = true; }

        const wrap = el('div', 'curator-reviews-list');
        wrap.appendChild(el('h1', 'curator-reviews-list-title', 'Waiting for your review'));
        if (failed) {
            const box = el('div', 'curator-review-state curator-state-down');
            box.appendChild(el('p', 'curator-state-text', 'The Curator did not answer. Wait a moment, then try again.'));
            const row = el('div', 'curator-state-actions');
            row.appendChild(retryButton());
            box.appendChild(row);
            wrap.appendChild(box);
        } else if (!reviews.length) {
            wrap.appendChild(el('p', 'curator-review-queue-empty', 'Nothing needs you right now. When the Curator finishes a job it will appear here.'));
        } else {
            const list = el('div', 'curator-review-queue-list');
            reviews.forEach(review => {
                const id = D.escapeHtml(review.job_id);
                const title = (review.title || '').trim() || review.job_id;
                const why = review.why || '';
                const question = review.question || '';
                const size = `+${review.additions || 0} -${review.deletions || 0}`;
                const age = review.updated_at ? relTime(review.updated_at) : '';
                const link = el('a', 'curator-review-queue-item', null, { attributes: { href: `/curator/review/${id}`, title: why } });
                link.appendChild(el('span', 'curator-review-queue-title', title));
                if (why) link.appendChild(el('span', 'curator-review-queue-why', why));
                if (question) link.appendChild(el('span', 'curator-review-queue-question', question));
                link.appendChild(el('span', 'curator-review-queue-meta', `${size} - ${age}`));
                list.appendChild(link);
            });
            wrap.appendChild(list);
        }
        content.replaceChildren(wrap);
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

    // Keyboard: j / k move between files, c focuses the first comment box.
    document.addEventListener('keydown', (e) => {
        if (e.target.tagName === 'INPUT' || e.target.tagName === 'TEXTAREA' || e.target.isContentEditable) return;
        if (!state.jobId) return;
        if (e.key === 'j') { e.preventDefault(); stepFile(1); }
        else if (e.key === 'k') { e.preventDefault(); stepFile(-1); }
        else if (e.key === 'c') {
            e.preventDefault();
            const first = document.querySelector('.curator-comment-toggle');
            if (first) first.click();
        }
    });

    function stepFile(dir) {
        const items = [...document.querySelectorAll('.curator-file-list-item')];
        if (!items.length) return;
        let i = items.findIndex(n => n.classList.contains('active'));
        i = (i + dir + items.length) % items.length;
        items[i].click();
        items[i].scrollIntoView({ behavior: 'smooth', block: 'nearest' });
    }

    if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', boot);
    else boot();

    // Exported for the comments and editor modules.
    window.curatorReviewPage = {
        loadReview,
        showReviewsList,
        state,
        setStatus,
        saveDrafts,
    };
})();
