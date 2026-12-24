// Curator Review diff rendering: file blocks, per-line comment threads,
// intra-line change highlighting, and folding of unchanged runs.
(function () {
    'use strict';

    // A run of unchanged lines longer than this collapses to a "Show 20 more"
    // expander. The first lines of the run stay visible for orientation.
    const FOLD_OVER = 24;
    const FOLD_STEP = 20;
    const FOLD_KEEP = 4;

    function escapeHtml(value) {
        return String(value == null ? '' : value)
            .replace(/&/g, '&amp;')
            .replace(/</g, '&lt;')
            .replace(/>/g, '&gt;')
            .replace(/"/g, '&quot;')
            .replace(/'/g, '&#39;');
    }

    function createElement(tag, className, textContent, attributes) {
        const e = document.createElement(tag);
        if (className) e.className = className;
        if (textContent !== undefined && textContent !== null) e.textContent = textContent;
        if (attributes) {
            Object.entries(attributes).forEach(([key, value]) => {
                if (key === 'dataset') {
                    Object.entries(value).forEach(([dk, dv]) => { e.dataset[dk] = dv; });
                } else if (key === 'attributes') {
                    Object.entries(value).forEach(([ak, av]) => { e.setAttribute(ak, av); });
                } else {
                    e.setAttribute(key, value);
                }
            });
        }
        return e;
    }

    function createText(t) { return document.createTextNode(t); }

    // The /api/jobs/{id}/diff endpoint returns raw string lines ("+foo", "-bar",
    // " context"). The /diff/file endpoint returns structured objects. This parser
    // converts raw strings to the structured format the renderer expects.
    function parseRawHunks(hunks) {
        return (hunks || []).map(hunk => {
            // Parse the hunk header to get starting line numbers: @@ -old_start,old_count +new_start,new_count @@
            const headerMatch = (hunk.header || '').match(/@@ -(\d+)(?:,\d+)? \+(\d+)(?:,\d+)? @@/);
            let oldLine = headerMatch ? parseInt(headerMatch[1], 10) : 1;
            let newLine = headerMatch ? parseInt(headerMatch[2], 10) : 1;

            const lines = (hunk.lines || [])
                .filter(raw => !raw.startsWith('\\')) // skip "no newline at end of file"
                .map(raw => {
                    if (raw.startsWith('+')) {
                        return { type: 'add', old: null, new: newLine++, text: raw.slice(1) };
                    } else if (raw.startsWith('-')) {
                        return { type: 'del', old: oldLine++, new: null, text: raw.slice(1) };
                    } else {
                        // context line (starts with space or is empty)
                        const text = raw.startsWith(' ') ? raw.slice(1) : raw;
                        return { type: 'context', old: oldLine++, new: newLine++, text };
                    }
                });

            return {
                header: hunk.header,
                old_start: hunk.old_start,
                old_count: hunk.old_count,
                new_start: hunk.new_start,
                new_count: hunk.new_count,
                lines,
            };
        });
    }

    // One shared icon builder: pass a single path string or an array of them.
    function svgIcon(paths, size) {
        const ns = 'http://www.w3.org/2000/svg';
        const s = document.createElementNS(ns, 'svg');
        s.setAttribute('viewBox', '0 0 24 24');
        s.setAttribute('width', size || 14);
        s.setAttribute('height', size || 14);
        s.setAttribute('fill', 'none');
        s.setAttribute('stroke', 'currentColor');
        s.setAttribute('stroke-width', '2');
        s.setAttribute('stroke-linecap', 'round');
        s.setAttribute('stroke-linejoin', 'round');
        s.setAttribute('aria-hidden', 'true');
        const list = Array.isArray(paths) ? paths : [paths];
        list.forEach(d => {
            const p = document.createElementNS(ns, 'path');
            p.setAttribute('d', d);
            s.appendChild(p);
        });
        return s;
    }

    // Word-level intra-line diff so the changed words read stronger.
    function computeInlineDiff(oldText, newText) {
        const oldWords = String(oldText || '').split(/(\s+)/);
        const newWords = String(newText || '').split(/(\s+)/);
        const m = oldWords.length, n = newWords.length;
        if (m * n > 250000) return null; // keep huge lines cheap
        const dp = Array.from({ length: m + 1 }, () => new Array(n + 1).fill(0));
        for (let i = 1; i <= m; i++) {
            for (let j = 1; j <= n; j++) {
                dp[i][j] = oldWords[i - 1] === newWords[j - 1]
                    ? dp[i - 1][j - 1] + 1
                    : Math.max(dp[i - 1][j], dp[i][j - 1]);
            }
        }
        const out = [];
        let i = m, j = n;
        while (i > 0 || j > 0) {
            if (i > 0 && j > 0 && oldWords[i - 1] === newWords[j - 1]) {
                out.unshift({ type: 'context', text: oldWords[i - 1] });
                i--; j--;
            } else if (j > 0 && (i === 0 || dp[i][j - 1] >= dp[i - 1][j])) {
                out.unshift({ type: 'add', text: newWords[j - 1] });
                j--;
            } else if (i > 0) {
                out.unshift({ type: 'del', text: oldWords[i - 1] });
                i--;
            }
        }
        return out;
    }

    function renderInlineDiff(parts) {
        const span = createElement('span');
        parts.forEach(part => {
            if (part.type === 'add') span.appendChild(createElement('span', 'curator-inline-add', part.text));
            else if (part.type === 'del') span.appendChild(createElement('span', 'curator-inline-del', part.text));
            else span.appendChild(createText(part.text));
        });
        return span;
    }

    function severityLabel(sev) {
        if (sev === 'high') return 'High';
        if (sev === 'medium') return 'Medium';
        if (sev === 'low') return 'Low';
        return '';
    }

    // One comment bubble: human notes and AI findings look different.
    function createCommentElement(comment) {
        const kind = comment.author_kind === 'ai' ? 'ai' : (comment.author_kind === 'person' ? 'human' : 'system');
        const wrap = createElement('div', `curator-comment curator-comment-${kind}`, null, {
            dataset: { commentId: comment.id || '' },
        });
        const header = createElement('div', 'curator-comment-header');
        const type = createElement('span', 'curator-comment-type', kind === 'ai' ? 'AI finding' : (kind === 'human' ? 'You' : 'Note'));
        if (comment.severity && kind === 'ai') type.textContent += ` - ${severityLabel(comment.severity)}`;
        header.appendChild(type);
        // 'You' is already the header type for human comments; naming it twice
        // would read as 'You You'.
        if (comment.author && comment.author !== 'You') header.appendChild(createElement('span', 'curator-comment-author', comment.author));
        if (comment.created_at) {
            const then = new Date(comment.created_at).getTime();
            const secs = Math.max(0, Math.round((Date.now() - then) / 1000));
            const timeAgo = secs < 60
                ? `${secs}s ago`
                : secs < 3600
                    ? `${Math.round(secs / 60)}m ago`
                    : secs < 86400
                        ? `${Math.round(secs / 3600)}h ago`
                        : `${Math.round(secs / 86400)}d ago`;
            header.appendChild(createElement('span', 'curator-comment-time', timeAgo));
        }
        wrap.appendChild(header);
        wrap.appendChild(createElement('div', 'curator-comment-body', comment.body || ''));
        if (comment.suggestion) {
            const sug = createElement('div', 'curator-comment-suggestion');
            sug.appendChild(createElement('span', 'curator-muted', 'Suggested change:'));
            sug.appendChild(createElement('code', null, comment.suggestion));
            wrap.appendChild(sug);
        }
        // An AI finding can be resolved once it is dealt with.
        if (kind === 'ai' && !comment.resolved && comment.id) {
            const resolve = createElement('button', 'btn btn-secondary btn-sm curator-resolve-btn', 'Resolve', {
                attributes: { type: 'button' },
            });
            resolve.onclick = async () => {
                resolve.disabled = true;
                try {
                    await window.curatorReviewAPI.patchJson(`comments/${encodeURIComponent(comment.id)}`, { resolved: true });
                    await window.curatorReviewPage.loadReview();
                } catch (err) {
                    window.curatorReviewPage.setStatus(`Could not resolve: ${err.message}`, 'error');
                    resolve.disabled = false;
                }
            };
            header.appendChild(resolve);
        }
        return wrap;
    }

    // The comment thread under one line: existing comments plus the draft box.
    function buildThread(lineKey, comments, state) {
        const thread = createElement('div', 'curator-comment-thread');
        thread.dataset.lineKey = lineKey;
        // AI findings stand at their line: they start open. Human threads start
        // closed and open when the line number is tapped.
        const hasAI = comments.some(c => c.author_kind === 'ai');
        if (!hasAI) thread.classList.add('d-none');
        comments.forEach(c => thread.appendChild(createCommentElement(c)));

        const form = createElement('form', 'curator-comment-form');
        const parts = lineKey.split(':');
        // 3-part key: path, side, lineNumber
        const path = parts.slice(0, -2).join(':');
        const side = parts[parts.length - 2];
        const line = parseInt(parts[parts.length - 1], 10) || 0;
        const label = createElement('label', null, '');
        label.setAttribute('for', `comment-${CSS.escape(lineKey)}`);
        const ta = createElement('textarea', 'curator-comment-input', '', {
            attributes: { id: `comment-${CSS.escape(lineKey)}`, placeholder: 'What should change here?', maxlength: '2000', rows: '3', 'aria-label': `Comment on ${path} line ${line}` },
        });
        const draft = state.drafts.get(lineKey);
        if (draft && draft.body) ta.value = draft.body;
        ta.addEventListener('input', () => {
            const d = state.drafts.get(lineKey) || { path, side, line, start_line: line };
            d.body = ta.value;
            state.drafts.set(lineKey, d);
            window.curatorReviewPage.saveDrafts();
        });

        const actions = createElement('div', 'curator-comment-form-actions');
        const submit = createElement('button', 'btn btn-primary btn-sm', 'Comment', { attributes: { type: 'submit' } });
        const cancel = createElement('button', 'btn btn-secondary btn-sm', 'Cancel', { attributes: { type: 'button' } });
        actions.append(cancel, submit);
        form.append(label, ta, actions);

        cancel.onclick = (e) => {
            e.preventDefault();
            ta.value = '';
            state.drafts.delete(lineKey);
            window.curatorReviewPage.saveDrafts();
            thread.classList.add('d-none');
        };
        form.onsubmit = async (e) => {
            e.preventDefault();
            const body = ta.value.trim();
            if (!body) return;
            submit.disabled = true;
            window.curatorReviewPage.setStatus('Posting your comment...', 'info');
            try {
                await window.curatorReviewAPI.postJson(`jobs/${encodeURIComponent(state.jobId)}/comments`, {
                    path, side, line, start_line: line, body, head_sha: state.headSha, author: 'You',
                });
                state.drafts.delete(lineKey);
                window.curatorReviewPage.saveDrafts();
                window.curatorReviewPage.setStatus('Comment posted.', 'success');
                await window.curatorReviewPage.loadReview();
            } catch (err) {
                submit.disabled = false;
                window.curatorReviewPage.setStatus(`The comment did not post: ${err.message}`, 'error');
            }
        };
        thread.appendChild(form);
        return thread;
    }

    // Fold a run of unchanged lines: keep the first few, hide the rest behind
    // a "Show 20 more" button that reveals FOLD_STEP lines per press.
    function foldContextRun(run, container) {
        run.forEach((item, idx) => {
            if (idx < FOLD_KEEP) {
                container.appendChild(item.node);
            } else {
                item.node.classList.add('d-none');
                item.folded = true;
                container.appendChild(item.node);
            }
        });
        const hidden = run.length - FOLD_KEEP;
        if (hidden <= 0) return;
        const btn = createElement('button', 'curator-diff-fold', null, { attributes: { type: 'button' } });
        btn.appendChild(svgIcon('M6 9l6 6 6-6', 14));
        const label = createElement('span', null, `Show ${Math.min(FOLD_STEP, hidden)} more unchanged line${Math.min(FOLD_STEP, hidden) === 1 ? '' : 's'}`);
        btn.appendChild(label);
        btn.onclick = () => {
            const stillFolded = run.filter(item => item.folded);
            stillFolded.slice(0, FOLD_STEP).forEach(item => {
                item.node.classList.remove('d-none');
                item.folded = false;
            });
            const left = run.filter(item => item.folded).length;
            if (left > 0) {
                label.textContent = `Show ${Math.min(FOLD_STEP, left)} more unchanged line${Math.min(FOLD_STEP, left) === 1 ? '' : 's'}`;
            } else {
                btn.remove();
            }
        };
        container.appendChild(btn);
    }

    // One side of a line: its gutter (tap to comment) and its code.
    function buildSide(file, line, type, commentsByLocation, state, handlers) {
        const gutterSide = createElement('div', `curator-diff-side curator-side-${type}`);
        // The empty side of an added-only or removed-only row passes line=null;
        // guard every line access so the row still renders (its gutter is hidden).
        const isDel = !!line && line.type === 'del';
        const lineSide = isDel ? 'old' : 'new';
        const lineNum = line ? (isDel ? (line.old || 0) : (line.new || 0)) : 0;
        const lineKey = `${file.path}:${lineSide}:${lineNum}`;
        const comments = commentsByLocation[lineKey] || [];

        // The empty half of a pair row has no number, no code and no height,
        // so an added or removed line alone takes ONE row. In split layout
        // the grid stretches this side so the columns stay aligned.
        if (type === 'empty') return { side: gutterSide, lineKey, comments };

        const gutter = createElement('button', 'curator-diff-line-gutter', null, {
                attributes: {
                    type: 'button',
                    'aria-label': `Comment on ${file.path} line ${(line && (line.new || line.old)) || ''}`,
                    'aria-expanded': String(comments.some(c => c.author_kind === 'ai')),
                },
            });
        if (type !== 'empty') {
            gutter.appendChild(createElement('span', 'curator-diff-line-num', String(lineNum || '')));
            const bubble = createElement('span', `curator-comment-toggle ${comments.length ? 'curator-comment-toggle-has' : ''}`);
            bubble.appendChild(svgIcon('M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z', 13));
            if (comments.length) bubble.setAttribute('data-count', String(comments.length));
            gutter.appendChild(bubble);
            // Always build the thread when the line number gutter is tapped,
            // even if there are no existing comments yet. The thread is a sibling
            // after the gutter, created once and toggled with d-none.
            gutter.onclick = () => {
                // Find the thread sibling (it is inserted right after the gutter).
                let threadNode = null;
                const sibling = gutter.nextElementSibling;
                if (sibling && sibling.classList && sibling.classList.contains('curator-comment-thread')) {
                    threadNode = sibling;
                }
                // Create the thread only when absent, as a sibling after the gutter.
                if (!threadNode) {
                    threadNode = buildThread(lineKey, commentsByLocation[lineKey] || [], state);
                    gutter.parentNode.insertBefore(threadNode, gutter.nextSibling);
                }
                // Toggle visibility.
                const wasHidden = threadNode.classList.contains('d-none');
                threadNode.classList.toggle('d-none', !wasHidden);
                if (wasHidden) {
                    const ta = threadNode.querySelector('.curator-comment-input');
                    if (ta) ta.focus();
                }
                gutter.setAttribute('aria-expanded', String(wasHidden));
            };
        } else {
            // The empty half of a pair row has no number, no code and no
            // height, so an added or removed line alone takes ONE row. In
            // split layout the grid stretches the present side across.
            return { side: gutterSide, lineKey, comments };
        }
        gutterSide.appendChild(gutter);
        // Comments already on this line get their thread built once, right
        // after the gutter, so a tap toggles this exact node and never adds
        // a second copy under the row. The code content comes last, so the
        // thread really is the gutter's next sibling.
        if (comments.length) gutterSide.appendChild(buildThread(lineKey, comments, state));

        const content = createElement('div', 'curator-diff-line-content');
        content.appendChild(createElement('span', 'curator-diff-line-prefix', type === 'add' ? '+' : (type === 'del' ? '-' : '')));
        content.appendChild(createElement('span', 'curator-diff-line-text', line && line.text != null ? String(line.text) : ''));
        // A row is about 20 px high, too small a target for a finger beside the
        // number, so on a touch screen the whole line opens the comment box.
        content.addEventListener('click', () => {
            if (!window.matchMedia('(pointer: coarse)').matches) return;
            if (String(window.getSelection() || '')) return;
            gutter.click();
        });
        gutterSide.appendChild(content);
        return { side: gutterSide, lineKey, comments };
    }

    // Keep track of which files have been loaded from the diff API so we can
    // lazily build their hunks when the user scrolls near them.
    const diffFilesByPath = {};
    // Live per-file context (comments, page state, handlers). These carry Maps
    // and functions that JSON cannot represent, so they are kept by reference
    // here instead of being serialised into dataset attributes.
    const fileContexts = {};

    // One file: header with status and counts, then hunks. Removed and added
    // lines pair into rows so the layout can go side by side as a choice.
    function createFileDiffElement(file, commentsByLocation, headSha, viewedFiles, state, handlers) {
        handlers = handlers || {};
        const wrapper = createElement('div', 'curator-diff-file');
        wrapper.dataset.file = file.path;
        diffFilesByPath[file.path] = file;

        const header = createElement('div', 'curator-diff-file-header');
        header.appendChild(createElement('span', `curator-pill curator-diff-status-${file.status}`, file.status));
        header.appendChild(createElement('code', null, file.path));
        header.appendChild(createElement('span', 'curator-muted', `+${file.additions || 0} -${file.deletions || 0}`));

        const viewedKey = `${headSha}:${file.path}`;
        const isViewed = viewedFiles.has(viewedKey);
        const viewBtn = createElement('button', `curator-view-toggle btn btn-sm ${isViewed ? 'viewed' : ''}`, isViewed ? 'Viewed' : 'Mark viewed', {
            dataset: { file: file.path },
            attributes: { type: 'button', 'aria-pressed': String(isViewed), 'aria-label': `Mark ${file.path} as viewed` },
        });
        viewBtn.onclick = () => (handlers.onToggleViewed || (() => { }))(file.path);
        header.appendChild(viewBtn);
        wrapper.appendChild(header);

        if (file.binary) {
            wrapper.appendChild(createElement('div', 'curator-diff-notice', 'This is a binary file, so there is nothing to read here.'));
            return wrapper;
        }
        if (file.too_large) {
            wrapper.appendChild(createElement('div', 'curator-diff-notice', 'This file is too large to show in full. Open it in the editor to see everything.'));
            return wrapper;
        }
        if (file.generated) {
            wrapper.appendChild(createElement('div', 'curator-diff-notice', 'This file was generated, so small differences are normal.'));
        }

        // Render an initial summary for the file; the full hunks will be
        // loaded lazily when the file element intersects the viewport.
        const hunksBox = createElement('div', 'curator-diff-hunks');
        wrapper.appendChild(hunksBox);

        // If this file has many changed lines, start collapsed behind a
        // 'Show N lines' button: the code stays out of the DOM until asked
        // for, so the initial page stays light even on huge jobs.
        const totalChanges = (file.additions || 0) + (file.deletions || 0);
        if (totalChanges > 400) {
            wrapper.dataset.collapsed = 'true';
            hunksBox.classList.add('d-none');
            const collapseBtn = createElement('button', 'curator-diff-collapse btn btn-sm', `Show ${totalChanges} lines`, {
                attributes: { type: 'button', 'aria-expanded': 'false', 'aria-label': `Show all ${totalChanges} changed lines` },
            });
            collapseBtn.onclick = () => {
                const wasCollapsed = wrapper.dataset.collapsed === 'true';
                wrapper.dataset.collapsed = wasCollapsed ? 'false' : 'true';
                // Expanding for the first time builds the hunks now.
                if (wasCollapsed && wrapper.dataset.loaded !== 'true') {
                    wrapper.dataset.loaded = 'true';
                    loadFileHunks(wrapper);
                }
                hunksBox.classList.toggle('d-none', !wasCollapsed);
                collapseBtn.textContent = wasCollapsed ? 'Show fewer lines' : `Show ${totalChanges} lines`;
                collapseBtn.setAttribute('aria-expanded', String(wasCollapsed));
            };
            wrapper.insertBefore(collapseBtn, hunksBox);
        }

        // Store context for lazy hunk loading by reference (state holds a Map
        // and handlers holds functions, which JSON.stringify would drop).
        fileContexts[file.path] = { commentsByLocation, state, handlers };

        // Initialize the IntersectionObserver once (it's cheap) and register this file.
        initDiffObserver();
        diffObserver.observe(wrapper);

        return wrapper;
    }

    // Lazy-build file code when it intersects the viewport; keep initial
    // element count low so the page loads within 1 s even for 138k-line jobs.
    const lazyLoadOptions = {
        rootMargin: '200px',            // start loading 200 px before element enters view
        threshold: 0.1,                 // at least 10% of element must be visible
    };

    let diffObserver = null;
    function initDiffObserver() {
        if (diffObserver) return;
        diffObserver = new IntersectionObserver((entries) => {
            entries.forEach(entry => {
                if (entry.isIntersecting) {
                    const fileEl = entry.target;
                    // A file collapsed behind 'Show N lines' waits for the tap.
                    if (fileEl.dataset.collapsed === 'true') return;
                    if (fileEl.dataset.loaded !== 'true') {
                        fileEl.dataset.loaded = 'true';
                        loadFileHunks(fileEl);
                    }
                }
            });
        }, lazyLoadOptions);
    }

    function loadFileHunks(fileEl) {
        const file = diffFilesByPath[fileEl.dataset.file];
        if (!file) return;
        // Build and append the hunks; the file already has its data from the diff API.
        const hunksBox = fileEl.querySelector('.curator-diff-hunks');
        if (!hunksBox) return;
        // Render all hunks (the API data is already parsed by loadReview).
        // The context is kept by reference so Maps and functions survive.
        const ctx = fileContexts[fileEl.dataset.file] || {};
        renderHunks(file, hunksBox, ctx.commentsByLocation || {}, ctx.state || {}, ctx.handlers || {});
    }

    function renderHunks(file, container, commentsByLocation, state, handlers) {
        const hunksBox = container;
        (file.hunks || []).forEach(hunk => {
            const hunkEl = createElement('div', 'curator-diff-hunk');
            if (hunk.header) hunkEl.appendChild(createElement('div', 'curator-diff-hunk-header', hunk.header));

            let contextRun = [];
            const flushRun = () => {
                if (contextRun.length > FOLD_OVER) {
                    foldContextRun(contextRun, hunkEl);
                } else {
                    contextRun.forEach(item => hunkEl.appendChild(item.node));
                }
                contextRun = [];
            };

            const emitPair = (delLine, addLine) => {
                const row = createElement('div', 'curator-diff-line curator-diff-pair');
                if (delLine) row.classList.add('has-del');
                if (addLine) row.classList.add('has-add');
                const delSide = buildSide(file, delLine, delLine ? 'del' : 'empty', commentsByLocation, state, handlers);
                const addSide = buildSide(file, addLine, addLine ? 'add' : 'empty', commentsByLocation, state, handlers);
                if (delLine && addLine) {
                    const parts = computeInlineDiff(delLine.text, addLine.text);
                    if (parts) {
                        const setText = (built, wanted) => {
                            const span = built.side.querySelector('.curator-diff-line-text');
                            if (span) span.replaceChildren(renderInlineDiff(parts.filter(p => p.type === 'context' || p.type === wanted)));
                        };
                        setText(delSide, 'del');
                        setText(addSide, 'add');
                    }
                }
                row.append(delSide.side, addSide.side);
                return row;
            };

            const lines = hunk.lines || [];
            let i = 0;
            while (i < lines.length) {
                const line = lines[i];
                const type = line.type === 'add' ? 'add' : (line.type === 'del' ? 'del' : 'context');
                if (type === 'del') {
                    flushRun();
                    const dels = [];
                    let j = i;
                    while (j < lines.length && lines[j].type === 'del') dels.push(lines[j++]);
                    const adds = [];
                    while (j < lines.length && lines[j].type === 'add') adds.push(lines[j++]);
                    const pairs = Math.max(dels.length, adds.length);
                    for (let k = 0; k < pairs; k++) hunkEl.appendChild(emitPair(dels[k], adds[k]));
                    i = j;
                } else if (type === 'add') {
                    flushRun();
                    hunkEl.appendChild(emitPair(null, line));
                    i += 1;
                } else {
                    const row = createElement('div', 'curator-diff-line curator-diff-context');
                    const side = buildSide(file, line, 'context', commentsByLocation, state, handlers);
                    row.appendChild(side.side);
                    contextRun.push({ node: row, folded: false });
                    i += 1;
                }
            }
            flushRun();
            hunksBox.appendChild(hunkEl);
        });
    }

    // Exported: the page module owns layout; this module owns the code view.
    window.curatorReviewDiff = {
        escapeHtml,
        createElement,
        createText,
        createCommentElement,
        createFileDiffElement,
        computeInlineDiff,
        parseRawHunks,
        svgIcon,
    };
})();
