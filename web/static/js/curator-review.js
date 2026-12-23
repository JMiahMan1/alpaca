// Curator Review tab: human code review of AI-generated changes.
// The dashboard relays /api/curator/* to the alpaca-curator service.
// Pure helpers are exported for node tests only.
(function () {

function escapeHtml(value) {
    return String(value == null ? '' : value)
        .replace(/&/g, '&amp;')
        .replace(/</g, '&lt;')
        .replace(/>/g, '&gt;')
        .replace(/"/g, '&quot;')
        .replace(/'/g, '&#39;');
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

function relTime(iso) {
    const then = new Date(iso).getTime();
    if (!iso || Number.isNaN(then)) return '';
    const secs = Math.max(0, Math.round((Date.now() - then) / 1000));
    if (secs < 60) return `${secs}s ago`;
    if (secs < 3600) return `${Math.round(secs / 60)}m ago`;
    if (secs < 86400) return `${Math.round(secs / 3600)}h ago`;
    return `${Math.round(secs / 86400)}d ago`;
}

function reviewDecisionLabel(decision) {
    if (decision === 'approved') return 'Approved';
    if (decision === 'accepted') return 'Accepted';
    if (decision === 'accepted_with_fixes') return 'Accepted with fixes';
    if (decision === 'rejected') return 'Rejected';
    if (decision === 'ai_reviewed_committed') return 'AI reviewed & committed';
    if (decision === 'committed_and_pushed') return 'Committed & pushed';
    if (decision === 'ai_issues_found') return 'AI found issues';
    if (decision === 'needs_fixes') return 'Needs fixes';
    return 'Not reviewed';
}

function reviewDecisionClass(decision) {
    if (decision === 'approved' || decision === 'accepted' || decision === 'ai_reviewed_committed' || decision === 'committed_and_pushed')
        return 'curator-ok';
    if (decision === 'accepted_with_fixes' || decision === 'ai_issues_found' || decision === 'needs_fixes')
        return 'curator-throttled';
    if (decision === 'rejected')
        return 'curator-bad';
    return 'curator-unknown';
}

function commentTypeClass(authorKind) {
    if (authorKind === 'person') return 'curator-comment-human';
    if (authorKind === 'ai') return 'curator-comment-ai';
    return 'curator-comment-unknown';
}

function commentTypeLabel(authorKind) {
    if (authorKind === 'person') return 'Human';
    if (authorKind === 'ai') return 'AI finding';
    return 'Unknown';
}

function severityClass(severity) {
    if (severity === 'high') return 'curator-severity-high';
    if (severity === 'medium') return 'curator-severity-medium';
    if (severity === 'low') return 'curator-severity-low';
    return '';
}

function severityLabel(severity) {
    if (severity === 'high') return 'High';
    if (severity === 'medium') return 'Medium';
    if (severity === 'low') return 'Low';
    return '';
}

// Parse the structured diff JSON from the API (not unified diff text).
// Expected structure: { files: [{ path, old_path, status, additions, deletions, generated, too_large, hunks: [{ header, old_start, old_lines, new_start, new_lines, lines: [{ type, old, new, text }] }] }] }
function parseStructuredDiff(diffData) {
    if (!diffData || !diffData.files) return [];
    return diffData.files.map(file => ({
        path: file.path,
        oldPath: file.old_path,
        status: file.status,
        additions: file.additions,
        deletions: file.deletions,
        generated: file.generated,
        tooLarge: file.too_large,
        binary: file.binary,
        hunks: (file.hunks || []).map(hunk => ({
            header: hunk.header,
            oldStart: hunk.old_start,
            oldLines: hunk.old_lines,
            newStart: hunk.new_start,
            newLines: hunk.new_lines,
            lines: (hunk.lines || []).map(line => ({
                type: line.type, // 'context' | 'add' | 'del'
                oldNum: line.old,
                newNum: line.new,
                content: line.text
            }))
        }))
    }));
}

// Create DOM element with textContent only (no innerHTML)
function createElement(tag, className, textContent, attributes) {
    const el = document.createElement(tag);
    if (className) el.className = className;
    if (textContent !== undefined && textContent !== null) el.textContent = textContent;
    if (attributes) {
        Object.entries(attributes).forEach(([key, value]) => {
            if (key === 'dataset') {
                Object.entries(value).forEach(([dk, dv]) => el.dataset[dk] = dv);
            } else {
                el.setAttribute(key, value);
            }
        });
    }
    return el;
}

function createText(text) {
    return document.createTextNode(text);
}

// Render a comment using DOM elements (textContent only)
function createCommentElement(comment) {
    const wrapper = createElement('div', `curator-comment ${commentTypeClass(comment.author_kind)}`, null, {
        dataset: { commentId: comment.id }
    });

    const header = createElement('div', 'curator-comment-header');
    const typeSpan = createElement('span', 'curator-comment-type', commentTypeLabel(comment.author_kind));
    if (comment.severity) {
        typeSpan.classList.add(severityClass(comment.severity));
    }
    const authorSpan = createElement('span', 'curator-comment-author', comment.author);
    const timeSpan = createElement('span', 'curator-comment-time', relTime(comment.created_at));
    header.append(typeSpan, authorSpan, timeSpan);

    const body = createElement('div', 'curator-comment-body', comment.body);

    // Resolve button for AI findings
    if (comment.author_kind === 'ai' && !comment.resolved) {
        const resolveBtn = createElement('button', 'btn btn-secondary btn-sm curator-resolve-btn', 'Resolve', {
            dataset: { commentId: comment.id }
        });
        header.appendChild(resolveBtn);
    }

    // Suggestion display
    if (comment.suggestion) {
        const suggestionDiv = createElement('div', 'curator-comment-suggestion');
        const label = createElement('span', 'curator-muted', 'Suggested change:');
        const code = createElement('code', null, comment.suggestion);
        suggestionDiv.append(label, code);
        wrapper.append(header, body, suggestionDiv);
    } else {
        wrapper.append(header, body);
    }

    return wrapper;
}

// Render a file diff using DOM elements
function createFileDiffElement(file, commentsByLocation, headSha, viewedFiles) {
    const wrapper = createElement('div', 'curator-diff-file', null, {
        dataset: { file: file.path }
    });

    // File header with status and +/- counts
    const header = createElement('div', 'curator-diff-file-header');
    const statusBadge = createElement('span', `curator-pill curator-diff-status-${file.status}`, file.status);
    const pathSpan = createElement('code', null, file.path);
    const statsSpan = createElement('span', 'curator-muted', `(+${file.additions} -${file.deletions})`);
    
    // Viewed tick
    const viewedKey = `viewed:${headSha}:${file.path}`;
    const isViewed = viewedFiles.has(viewedKey);
    const viewBtn = createElement('button', `btn btn-sm curator-view-toggle ${isViewed ? 'viewed' : ''}`, isViewed ? '✓ Viewed' : 'Mark viewed', {
        dataset: { file: file.path }
    });

    // Fold toggle button
    const foldToggle = createElement('button', 'curator-diff-fold-toggle btn btn-sm', '▲', {
        dataset: { fold: 'true' },
        attributes: { type: 'button', 'aria-label': 'Fold/unfold hunk' }
    });
    foldToggle.style.minWidth = '24px';
    foldToggle.style.minHeight = '24px';
    foldToggle.style.padding = '0';
    foldToggle.style.fontSize = '0.7rem';
    foldToggle.style.lineHeight = '1';

    header.append(statusBadge, pathSpan, statsSpan, viewBtn, foldToggle);

    // Fold generated/large/binary files
    if (file.binary) {
        const notice = createElement('div', 'curator-diff-notice curator-muted', 'Binary file - no diff available');
        wrapper.append(header, notice);
        return wrapper;
    }
    if (file.tooLarge) {
        const notice = createElement('div', 'curator-diff-notice curator-muted', 'File too large to display fully');
        wrapper.append(header, notice);
        // Still show what we have
    }
    if (file.generated) {
        const notice = createElement('div', 'curator-diff-notice curator-muted', 'Generated file');
        header.appendChild(notice);
    }

    const hunksContainer = createElement('div', 'curator-diff-hunks');
    file.hunks.forEach(hunk => {
        const hunkEl = createElement('div', 'curator-diff-hunk');
        
        // Hunk header
        const hunkHeader = createElement('div', 'curator-diff-hunk-header', hunk.header);
        hunkEl.appendChild(hunkHeader);

        hunk.lines.forEach(line => {
            const lineEl = createElement('div', `curator-diff-line ${line.type === 'add' ? 'curator-diff-add' : (line.type === 'del' ? 'curator-diff-del' : '')}`);
            
            const gutter = createElement('div', 'curator-diff-line-gutter');
            
            const oldNum = line.oldNum != null ? createElement('span', 'curator-diff-line-num curator-diff-old-num', String(line.oldNum), { dataset: { line: String(line.oldNum) } }) : createElement('span', 'curator-diff-line-num curator-diff-old-num');
            const newNum = line.newNum != null ? createElement('span', 'curator-diff-line-num curator-diff-new-num', String(line.newNum), { dataset: { line: String(line.newNum) } }) : createElement('span', 'curator-diff-line-num curator-diff-new-num');
            
            // Comment toggle button
            const lineKey = `${file.path}:${line.newNum || line.oldNum}`;
            const comments = commentsByLocation[lineKey] || [];
            const hasComments = comments.length > 0;
            const commentBtn = createElement('button', `curator-comment-toggle ${hasComments ? 'curator-comment-toggle-has' : ''}`, '💬', {
                dataset: { lineKey },
                attributes: { 'aria-label': `${comments.length} comment${comments.length === 1 ? '' : 's'}` }
            });
            commentBtn.style.minWidth = '44px';
            commentBtn.style.minHeight = '44px';

            gutter.append(oldNum, newNum, commentBtn);

            const content = createElement('div', 'curator-diff-line-content');
            const prefix = createElement('span', 'curator-diff-line-prefix', line.type === 'add' ? '+' : (line.type === 'del' ? '-' : ' '));
            const text = createElement('span', 'curator-diff-line-text', line.content);
            content.append(prefix, text);

            // Comment thread (initially hidden)
            const thread = createElement('div', 'curator-comment-thread d-none', null, { dataset: { lineKey } });
            comments.forEach(c => thread.appendChild(createCommentElement(c)));
            
            // Comment form
            const form = createElement('form', 'curator-comment-form', null, { dataset: { lineKey } });
            const textarea = createElement('textarea', 'curator-comment-input', '', {
                attributes: { placeholder: 'Add a comment...', maxlength: '2000', 'aria-label': 'Comment', rows: '3' }
            });
            textarea.style.minHeight = '80px';
            
            // Restore draft if exists
            const draft = reviewState.draftComments.get(lineKey);
            if (draft && draft.body) {
                textarea.value = draft.body;
            }
            
            // Save draft on input
            textarea.addEventListener('input', () => {
                const draftData = reviewState.draftComments.get(lineKey) || { path: '', side: 'new', line: 0, start_line: 0 };
                draftData.body = textarea.value;
                reviewState.draftComments.set(lineKey, draftData);
                saveDrafts();
            });
            
            const actions = createElement('div', 'curator-comment-form-actions');
            const submitBtn = createElement('button', 'btn btn-primary btn-sm', 'Comment', { attributes: { type: 'submit' } });
            const cancelBtn = createElement('button', 'btn btn-secondary btn-sm curator-comment-cancel', 'Cancel', { attributes: { type: 'button' } });
            actions.append(submitBtn, cancelBtn);
            form.append(textarea, actions);
            thread.appendChild(form);

            lineEl.append(gutter, content, thread);
            hunkEl.appendChild(lineEl);
        });
        hunksContainer.appendChild(hunkEl);
    });

    wrapper.append(header, hunksContainer);
    return wrapper;
}

// Render Changes tab using structured diff
function renderChangesTab(review, comments, headSha, viewedFiles) {
    const container = createElement('div', 'curator-changes-tab');
    
    if (!review || !review.files || !review.files.length) {
        container.appendChild(createElement('div', 'curator-empty', 'No changes in this review.'));
        return container;
    }

    // File list sidebar (searchable)
    const fileList = createElement('div', 'curator-file-list');
    const searchInput = createElement('input', 'curator-file-search', '', {
        attributes: { type: 'search', placeholder: 'Filter files...', 'aria-label': 'Filter files' }
    });
    fileList.appendChild(searchInput);

    const fileListUl = createElement('ul', 'curator-file-list-items');
    review.files.forEach(file => {
        const li = createElement('li', 'curator-file-list-item', null, { dataset: { file: file.path } });
        const statusBadge = createElement('span', `curator-pill curator-diff-status-${file.status}`, file.status);
        const pathSpan = createElement('code', null, file.path);
        const statsSpan = createElement('span', 'curator-muted', `(+${file.additions} -${file.deletions})`);
        const viewBtn = createElement('button', `btn btn-sm curator-view-toggle ${viewedFiles.has(`viewed:${headSha}:${file.path}`) ? 'viewed' : ''}`, 'View', { dataset: { file: file.path } });
        li.append(statusBadge, pathSpan, statsSpan, viewBtn);
        fileListUl.appendChild(li);
    });
    fileList.appendChild(fileListUl);

    // Diff view
    const diffView = createElement('div', 'curator-diff-view');
    
    // Build comments by location
    const commentsByLocation = {};
    (comments || []).forEach(c => {
        if (c.path && c.line) {
            const key = `${c.path}:${c.line}`;
            if (!commentsByLocation[key]) commentsByLocation[key] = [];
            commentsByLocation[key].push(c);
        }
    });

    review.files.forEach(file => {
        diffView.appendChild(createFileDiffElement(file, commentsByLocation, headSha, viewedFiles));
    });

    container.append(fileList, diffView);
    return container;
}

// Render Commits tab
function renderCommitsTab(review) {
    const container = createElement('div', 'curator-commits-tab');
    
    if (!review || !review.commits || !review.commits.length) {
        container.appendChild(createElement('div', 'curator-empty', 'No commits in this review.'));
        return container;
    }

    const list = createElement('div', 'curator-commits-list');
    review.commits.forEach(commit => {
        const item = createElement('div', 'curator-commit-item');
        const header = createElement('div', 'curator-commit-header');
        const sha = createElement('code', 'curator-commit-sha', commit.sha.slice(0, 12));
        const subject = createElement('span', 'curator-commit-subject', commit.subject || '');
        header.append(sha, subject);

        const meta = createElement('div', 'curator-commit-meta');
        const author = createElement('span', 'curator-commit-author', commit.author || '');
        const time = createElement('span', 'curator-commit-time', relTime(commit.at));
        meta.append(author, time);

        item.append(header, meta);
        if (commit.body) {
            const body = createElement('div', 'curator-commit-body', commit.body);
            item.appendChild(body);
        }
        list.appendChild(item);
    });
    container.appendChild(list);
    return container;
}

// Render Conversation tab
function renderConversationTab(comments) {
    const container = createElement('div', 'curator-conversation-tab');
    
    if (!comments || !comments.length) {
        container.appendChild(createElement('div', 'curator-empty', 'No comments yet.'));
        return container;
    }

    // Group by path:line
    const grouped = {};
    comments.forEach(c => {
        const key = c.path && c.line ? `${c.path}:${c.line}` : 'general';
        if (!grouped[key]) grouped[key] = [];
        grouped[key].push(c);
    });

    const list = createElement('div', 'curator-conversation-list');
    Object.entries(grouped).forEach(([key, threadComments]) => {
        const thread = createElement('div', 'curator-conversation-thread');
        const threadHeader = createElement('div', 'curator-conversation-thread-header');
        if (key === 'general') {
            threadHeader.appendChild(createElement('span', 'curator-muted', 'General discussion'));
        } else {
            threadHeader.appendChild(createElement('code', 'curator-conversation-location', key));
        }
        thread.appendChild(threadHeader);
        threadComments.forEach(c => thread.appendChild(createCommentElement(c)));
        list.appendChild(thread);
    });
    container.appendChild(list);

    // General comment form
    const form = createElement('form', 'curator-general-comment-form');
    const label = createElement('div', 'curator-detail-label', 'Add a general comment');
    const textarea = createElement('textarea', 'curator-comment-input', '', {
        attributes: { placeholder: 'Add a general comment...', maxlength: '2000', 'aria-label': 'General comment', rows: '3' }
    });
    const generalKey = 'general';
    
    // Restore draft if exists
    const generalDraft = reviewState.draftComments.get(generalKey);
    if (generalDraft && generalDraft.body) {
        textarea.value = generalDraft.body;
    }
    
    // Save draft on input
    textarea.addEventListener('input', () => {
        const draftData = reviewState.draftComments.get(generalKey) || { path: '', side: '', line: 0, start_line: 0 };
        draftData.body = textarea.value;
        reviewState.draftComments.set(generalKey, draftData);
        saveDrafts();
    });
    
    const actions = createElement('div', 'curator-comment-form-actions');
    const submitBtn = createElement('button', 'btn btn-primary btn-sm', 'Comment', { attributes: { type: 'submit' } });
    actions.appendChild(submitBtn);
    form.append(label, textarea, actions);
    container.appendChild(form);

    return container;
}

// The review page state machine.
let reviewState = {
    jobId: null,
    review: null,
    comments: [],
    activeTab: 'changes',
    loading: false,
    viewedFiles: new Set(),
    draftComments: new Map(), // lineKey -> { body, path, side, line, start_line }
    headSha: null,
    // Editor state
    editorFiles: [], // [{ path, content, blob_sha, originalContent, dirty: boolean, error?: string }]
    editorCurrentFile: null, // index in editorFiles
    editorOriginalContent: '', // for diff comparison
};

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

async function postJson(path, body) {
    const res = await fetch(`/api/curator/${path}`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body),
    });
    let data = {};
    try { data = await res.json(); } catch (_e) { data = {}; }
    if (!res.ok) {
        const msg = data.error || data.detail || `HTTP ${res.status}`;
        const err = new Error(typeof msg === 'string' ? msg : JSON.stringify(msg));
        err.status = res.status;
        err.data = data;
        throw err;
    }
    return data;
}

async function patchJson(path, body) {
    const res = await fetch(`/api/curator/${path}`, {
        method: 'PATCH',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body),
    });
    let data = {};
    try { data = await res.json(); } catch (_e) { data = {}; }
    if (!res.ok) {
        const msg = data.error || data.detail || `HTTP ${res.status}`;
        const err = new Error(typeof msg === 'string' ? msg : JSON.stringify(msg));
        err.status = res.status;
        err.data = data;
        throw err;
    }
    return data;
}

async function deleteJson(path) {
    const res = await fetch(`/api/curator/${path}`, { method: 'DELETE' });
    let data = {};
    try { data = await res.json(); } catch (_e) { data = {}; }
    if (!res.ok) {
        const msg = data.error || data.detail || `HTTP ${res.status}`;
        const err = new Error(typeof msg === 'string' ? msg : JSON.stringify(msg));
        err.status = res.status;
        err.data = data;
        throw err;
    }
    return data;
}

function setStatus(text, isError = false) {
    const el = document.getElementById('curator-review-status');
    if (el) {
        el.textContent = text;
        el.className = isError ? 'curator-review-status curator-error' : 'curator-review-status';
    }
}

function showLoading(show) {
    const overlay = document.getElementById('curator-review-loading');
    if (overlay) overlay.classList.toggle('d-none', !show);
    reviewState.loading = show;
}

// Load draft comments from localStorage
function loadDrafts() {
    try {
        const stored = localStorage.getItem(`curator-drafts-${reviewState.jobId}`);
        if (stored) {
            const drafts = JSON.parse(stored);
            reviewState.draftComments = new Map(Object.entries(drafts));
        }
    } catch (_e) {
        reviewState.draftComments = new Map();
    }
}

function saveDrafts() {
    try {
        const obj = Object.fromEntries(reviewState.draftComments);
        localStorage.setItem(`curator-drafts-${reviewState.jobId}`, JSON.stringify(obj));
    } catch (_e) {}
}

function loadViewedFiles() {
    try {
        const stored = localStorage.getItem(`curator-viewed-${reviewState.headSha}`);
        if (stored) {
            reviewState.viewedFiles = new Set(JSON.parse(stored));
        }
    } catch (_e) {
        reviewState.viewedFiles = new Set();
    }
}

function saveViewedFiles() {
    if (!reviewState.headSha) return;
    try {
        localStorage.setItem(`curator-viewed-${reviewState.headSha}`, JSON.stringify([...reviewState.viewedFiles]));
    } catch (_e) {}
}

// Render tabs
function renderTabs() {
    const tabs = document.getElementById('curator-review-tabs');
    if (!tabs) return;
    tabs.replaceChildren(); // Clear first
    const tabItems = [
        { id: 'changes', label: 'Changes', count: reviewState.review?.files?.length || 0 },
        { id: 'commits', label: 'Commits', count: reviewState.review?.commits?.length || 0 },
        { id: 'conversation', label: 'Conversation', count: reviewState.comments?.length || 0 },
    ];
    tabItems.forEach(t => {
        const btn = createElement('button', `curator-subtab ${t.id === reviewState.activeTab ? 'active' : ''}`, '', {
            dataset: { tab: t.id },
            attributes: { type: 'button' }
        });
        const label = createText(t.label);
        btn.appendChild(label);
        if (t.count != null) {
            const count = createElement('span', 'curator-subtab-count', String(t.count));
            btn.appendChild(count);
        }
        tabs.appendChild(btn);
    });
}

// Render tab content using DOM
function renderTabContent() {
    const container = document.getElementById('curator-review-tab-content');
    if (!container) return;
    container.replaceChildren();
    let content;
    if (reviewState.activeTab === 'changes') {
        content = renderChangesTab(reviewState.review, reviewState.comments, reviewState.headSha, reviewState.viewedFiles);
    } else if (reviewState.activeTab === 'commits') {
        content = renderCommitsTab(reviewState.review);
    } else if (reviewState.activeTab === 'conversation') {
        content = renderConversationTab(reviewState.comments);
    }
    if (content) container.appendChild(content);
    attachListeners();
}

// Attach event listeners using delegation
function attachListeners() {
    // Tab switching
    const tabs = document.getElementById('curator-review-tabs');
    if (tabs) {
        tabs.onclick = (e) => {
            const btn = e.target.closest('[data-tab]');
            if (btn) switchTab(btn.dataset.tab);
        };
    }

    // Comment toggle buttons
    document.querySelectorAll('.curator-comment-toggle').forEach(btn => {
        btn.onclick = (e) => {
            e.stopPropagation();
            const lineKey = btn.dataset.lineKey;
            const thread = document.querySelector(`.curator-comment-thread[data-line-key="${CSS.escape(lineKey)}"]`);
            if (thread) thread.classList.toggle('d-none');
        };
    });

    // Comment forms
    document.querySelectorAll('.curator-comment-form').forEach(form => {
        form.onsubmit = async (e) => {
            e.preventDefault();
            const textarea = form.querySelector('.curator-comment-input');
            const body = textarea.value.trim();
            if (!body) return;
            const lineKey = form.dataset.lineKey;
            const [path, lineStr] = lineKey.split(':');
            const line = parseInt(lineStr, 10);
            setStatus('Posting comment...');
            try {
                await postJson(`jobs/${encodeURIComponent(reviewState.jobId)}/comments`, {
                    path,
                    side: 'new',
                    line,
                    start_line: line,
                    body,
                    head_sha: reviewState.headSha,
                    // author is injected by relay
                });
                textarea.value = '';
                reviewState.draftComments.delete(lineKey);
                saveDrafts();
                await loadReview();
                setStatus('Comment posted');
            } catch (err) {
                setStatus('Failed to post comment: ' + err.message, true);
            }
        };
    });

    document.querySelectorAll('.curator-comment-cancel').forEach(btn => {
        btn.onclick = (e) => {
            e.preventDefault();
            const form = btn.closest('.curator-comment-form');
            if (form) {
                const textarea = form.querySelector('.curator-comment-input');
                if (textarea) textarea.value = '';
                const thread = form.closest('.curator-comment-thread');
                if (thread) thread.classList.add('d-none');
            }
        };
    });

    // General comment form
    const generalForm = document.querySelector('.curator-general-comment-form');
    if (generalForm) {
        generalForm.onsubmit = async (e) => {
            e.preventDefault();
            const textarea = generalForm.querySelector('.curator-comment-input');
            const body = textarea.value.trim();
            if (!body) return;
            setStatus('Posting comment...');
            try {
                await postJson(`jobs/${encodeURIComponent(reviewState.jobId)}/comments`, {
                    body,
                    head_sha: reviewState.headSha,
                });
                textarea.value = '';
                reviewState.draftComments.delete('general');
                saveDrafts();
                await loadReview();
                setStatus('Comment posted');
            } catch (err) {
                setStatus('Failed to post comment: ' + err.message, true);
            }
        };
    }

    // Resolve buttons for AI findings
    document.querySelectorAll('.curator-resolve-btn').forEach(btn => {
        btn.onclick = async () => {
            const commentId = btn.dataset.commentId;
            setStatus('Resolving...');
            try {
                await patchJson(`comments/${encodeURIComponent(commentId)}`, { resolved: true });
                await loadReview();
                setStatus('Comment resolved');
            } catch (err) {
                setStatus('Failed to resolve: ' + err.message, true);
            }
        };
    });

    // View toggle for files
    document.querySelectorAll('.curator-view-toggle').forEach(btn => {
        btn.onclick = () => {
            const file = btn.dataset.file;
            const key = `viewed:${reviewState.headSha}:${file}`;
            if (reviewState.viewedFiles.has(key)) {
                reviewState.viewedFiles.delete(key);
                btn.classList.remove('viewed');
                btn.textContent = 'Mark viewed';
            } else {
                reviewState.viewedFiles.add(key);
                btn.classList.add('viewed');
                btn.textContent = '✓ Viewed';
            }
            saveViewedFiles();
            // Also update the other toggle (in file list vs diff view)
            document.querySelectorAll(`.curator-view-toggle[data-file="${CSS.escape(file)}"]`).forEach(b => {
                b.classList.toggle('viewed', reviewState.viewedFiles.has(key));
                b.textContent = reviewState.viewedFiles.has(key) ? '✓ Viewed' : (b.classList.contains('curator-file-list-item') ? 'View' : 'Mark viewed');
            });
        };
    });

    // Hunk fold toggle
    document.querySelectorAll('.curator-diff-fold-toggle').forEach(btn => {
        btn.onclick = (e) => {
            e.stopPropagation();
            const hunkEl = btn.closest('.curator-diff-hunk');
            if (hunkEl) {
                hunkEl.classList.toggle('curator-diff-hunk-folded');
                const isFolded = hunkEl.classList.contains('curator-diff-hunk-folded');
                btn.textContent = isFolded ? '▶' : '▲';
                btn.setAttribute('aria-expanded', !isFolded);
            }
        };
    });

    // File list item click -> show that file in diff view
    document.querySelectorAll('.curator-file-list-item').forEach(item => {
        item.onclick = () => {
            const file = item.dataset.file;
            const target = document.querySelector(`.curator-diff-file[data-file="${CSS.escape(file)}"]`);
            if (target) target.scrollIntoView({ behavior: 'smooth', block: 'start' });
        };
    });

    // File search
    const searchInput = document.querySelector('.curator-file-search');
    if (searchInput) {
        searchInput.oninput = () => {
            const query = searchInput.value.toLowerCase();
            document.querySelectorAll('.curator-file-list-item').forEach(item => {
                const path = item.dataset.file.toLowerCase();
                item.style.display = path.includes(query) ? '' : 'none';
            });
        };
    }
}

function renderVerdictBar() {
    const bar = document.getElementById('curator-review-verdict-bar');
    if (!bar) return;
    bar.replaceChildren();
    const actions = createElement('div', 'curator-review-verdict-actions');
    
    const isAwaiting = reviewState.review && (reviewState.review.state === 'awaiting_review' || reviewState.review.state === 'needs_human');
    const hasDecision = reviewState.review && reviewState.review.decision && reviewState.review.decision !== 'awaiting_review';
    
    if (!isAwaiting && !hasDecision) {
        return;
    }

    if (isAwaiting) {
        // Approve button
        const approveBtn = createElement('button', 'btn btn-primary', 'Approve', {
            dataset: { verdict: 'approve' },
            attributes: { type: 'button' }
        });
        approveBtn.style.minWidth = '140px';
        approveBtn.style.minHeight = '44px';
        
        // Change code myself button
        const changeBtn = createElement('button', 'btn btn-secondary', 'Change code myself', {
            dataset: { verdict: 'change_myself' },
            attributes: { type: 'button' }
        });
        changeBtn.style.minWidth = '140px';
        changeBtn.style.minHeight = '44px';
        
        // Send back with suggestions button
        const sendBackBtn = createElement('button', 'btn btn-secondary', 'Send back with suggestions', {
            dataset: { verdict: 'send_back' },
            attributes: { type: 'button' }
        });
        sendBackBtn.style.minWidth = '140px';
        sendBackBtn.style.minHeight = '44px';
        
        // Disapprove button
        const disapproveBtn = createElement('button', 'btn btn-danger', 'Disapprove', {
            dataset: { verdict: 'disapprove' },
            attributes: { type: 'button' }
        });
        disapproveBtn.style.minWidth = '140px';
        disapproveBtn.style.minHeight = '44px';
        
        // Save comments link
        const saveLink = createElement('a', 'curator-save-comments-link', 'Save comments', {
            attributes: { href: '#', style: 'margin-left:auto; display:flex; align-items:center; color:#38bdf8;' }
        });

        actions.append(approveBtn, changeBtn, sendBackBtn, disapproveBtn, saveLink);

        // Attach verdict handlers
        actions.querySelectorAll('[data-verdict]').forEach(btn => {
            btn.onclick = async () => {
                const verdict = btn.dataset.verdict;
                if (verdict === 'change_myself') {
                    openEditor();
                    return;
                }
                await submitVerdict(verdict);
            };
        });

        // Save comments handler
        saveLink.onclick = async (e) => {
            e.preventDefault();
            await submitVerdict('comment');
        };

    } else if (hasDecision) {
        const label = createElement('span', 'curator-review-verdict-label');
        const decisionText = createText('Decision: ');
        const pill = createElement('span', `curator-pill ${reviewDecisionClass(reviewState.review.decision)}`, reviewDecisionLabel(reviewState.review.decision));
        label.append(decisionText, pill);
        actions.appendChild(label);
    }
    bar.appendChild(actions);
}

async function submitVerdict(verdict, extraBody) {
    // Show confirmation panel for approve/disapprove/send_back
    if (verdict === 'approve' || verdict === 'disapprove' || verdict === 'send_back') {
        const confirmed = await showVerdictPanel(verdict);
        if (!confirmed) return;
        // For disapprove, the reason is in extraBody from the panel
        if (verdict === 'disapprove') {
            extraBody = { ...extraBody, body: confirmed.reason };
        } else if (verdict === 'send_back') {
            extraBody = { ...extraBody, body: confirmed.body };
        }
    }
    
    // For send_back, require body or comment (checked in panel, but double-check)
    if (verdict === 'send_back') {
        const hasComments = reviewState.comments.some(c => !c.resolved);
        const body = extraBody?.body;
        if (!body && !hasComments) {
            setStatus('Send back requires at least one comment or a fix suggestion.', true);
            return;
        }
    }

    setStatus(`Submitting ${verdict}...`);
    showLoading(true);
    
    // Use a per-panel idempotency key stored in reviewState
    if (!reviewState.verdictIdempotencyKeys) {
        reviewState.verdictIdempotencyKeys = {};
    }
    if (!reviewState.verdictIdempotencyKeys[verdict]) {
        reviewState.verdictIdempotencyKeys[verdict] = `${reviewState.jobId}-${verdict}-${crypto.randomUUID()}`;
    }
    const idempotencyKey = reviewState.verdictIdempotencyKeys[verdict];
    
    // Disable verdict buttons while sending
    const verdictButtons = document.querySelectorAll('[data-verdict]');
    verdictButtons.forEach(btn => { btn.disabled = true; });
    
    try {
        await postJson(`jobs/${encodeURIComponent(reviewState.jobId)}/verdict`, {
            verdict,
            body: extraBody?.body || '',
            head_sha: reviewState.headSha,
            idempotency_key: idempotencyKey,
        });
        setStatus('Verdict submitted');
        // Clear drafts on successful verdict
        localStorage.removeItem(`curator-drafts-${reviewState.jobId}`);
        // Clear the used idempotency key so a new panel gets a new key
        delete reviewState.verdictIdempotencyKeys[verdict];
        await loadReview();
    } catch (err) {
        if (err.status === 409 && err.data && err.data.head_sha) {
            // Stale - new changes arrived
            setStatus('New changes arrived. Reloading diff...');
            reviewState.headSha = err.data.head_sha;
            // Keep drafts, reload diff
            await loadReview();
        } else {
            setStatus('Failed to submit verdict: ' + err.message, true);
        }
    } finally {
        showLoading(false);
        verdictButtons.forEach(btn => { btn.disabled = false; });
    }
}

// Show in-page verdict confirmation panel (replaces confirm/prompt)
function showVerdictPanel(verdict) {
    return new Promise((resolve) => {
        const panel = createElement('div', 'curator-verdict-panel d-none');
        panel.setAttribute('role', 'dialog');
        panel.setAttribute('aria-modal', 'true');
        panel.setAttribute('aria-labelledby', 'curator-verdict-title');
        
        let title, message, showInput = false, inputLabel = '', inputPlaceholder = '', inputRequired = false;
        
        switch (verdict) {
            case 'approve':
                title = 'Approve this change?';
                message = 'This records your approval for the Curator. It does not merge or deploy.';
                break;
            case 'disapprove':
                title = 'Disapprove this change?';
                message = 'A reason is required.';
                showInput = true;
                inputLabel = 'Reason for disapproval';
                inputPlaceholder = 'Enter reason...';
                inputRequired = true;
                break;
            case 'send_back':
                title = 'Send back to AI with fix suggestions?';
                message = 'Optional: provide specific fix suggestions. At least one comment or suggestion is required.';
                showInput = true;
                inputLabel = 'Fix suggestions (optional)';
                inputPlaceholder = 'Describe the fixes needed...';
                inputRequired = false;
                break;
        }
        
        const titleEl = createElement('h3', null, title, { id: 'curator-verdict-title' });
        const msgEl = createElement('p', 'curator-muted', message);
        
        const inputWrapper = createElement('div', 'curator-verdict-input-wrapper');
        let textarea;
        if (showInput) {
            const label = createElement('label', 'curator-verdict-input-label', inputLabel);
            textarea = createElement('textarea', 'curator-verdict-input', '', {
                attributes: { placeholder: inputPlaceholder, maxlength: '2000', 'aria-label': inputLabel, rows: '3', required: inputRequired }
            });
            textarea.style.minHeight = '80px';
            textarea.style.width = '100%';
            textarea.style.boxSizing = 'border-box';
            inputWrapper.append(label, textarea);
        }
        
        const actions = createElement('div', 'curator-verdict-actions');
        const confirmBtn = createElement('button', 'btn btn-primary', 'Confirm', {
            attributes: { type: 'button' }
        });
        confirmBtn.style.minWidth = '100px';
        confirmBtn.style.minHeight = '44px';
        
        const cancelBtn = createElement('button', 'btn btn-secondary', 'Go back', {
            attributes: { type: 'button' }
        });
        cancelBtn.style.minWidth = '100px';
        cancelBtn.style.minHeight = '44px';
        
        actions.append(cancelBtn, confirmBtn);
        panel.append(titleEl, msgEl, inputWrapper, actions);
        
        // Add to document
        document.body.appendChild(panel);
        panel.classList.remove('d-none');
        
        // Focus trap: store previously focused element
        const previouslyFocused = document.activeElement;
        
        // Focus first focusable element in panel
        const focusableElements = panel.querySelectorAll('button, textarea, input, select, [tabindex]:not([tabindex="-1"])');
        if (focusableElements.length > 0) {
            focusableElements[0].focus();
        }
        
        const cleanup = () => {
            panel.classList.add('d-none');
            setTimeout(() => panel.remove(), 150);
            // Restore focus to previously focused element
            if (previouslyFocused && typeof previouslyFocused.focus === 'function') {
                previouslyFocused.focus();
            }
            // Remove escape listener
            document.removeEventListener('keydown', handleEscape);
        };
        
        // Focus trap: keep focus within panel
        const handleTab = (e) => {
            if (e.key !== 'Tab') return;
            const focusable = Array.from(focusableElements);
            const first = focusable[0];
            const last = focusable[focusable.length - 1];
            if (e.shiftKey && document.activeElement === first) {
                e.preventDefault();
                last.focus();
            } else if (!e.shiftKey && document.activeElement === last) {
                e.preventDefault();
                first.focus();
            }
        };
        panel.addEventListener('keydown', handleTab);
        
        confirmBtn.onclick = () => {
            if (showInput && inputRequired && (!textarea.value.trim())) {
                textarea.setAttribute('aria-invalid', 'true');
                textarea.focus();
                return;
            }
            const result = showInput ? { reason: textarea.value.trim(), body: textarea.value.trim() } : true;
            cleanup();
            panel.removeEventListener('keydown', handleTab);
            resolve(result);
        };
        
        cancelBtn.onclick = () => {
            cleanup();
            panel.removeEventListener('keydown', handleTab);
            resolve(false);
        };
        
        // Close on Escape
        const handleEscape = (e) => {
            if (e.key === 'Escape') {
                cleanup();
                panel.removeEventListener('keydown', handleTab);
                resolve(false);
            }
        };
        document.addEventListener('keydown', handleEscape);
    });
}

// Open the file editor for "Change code myself"
function openEditor() {
    const editorModal = document.getElementById('curator-editor-modal');
    if (!editorModal) return;
    editorModal.classList.remove('d-none');
    // Initialize editor state
    reviewState.editorFiles = [];
    reviewState.editorCurrentFile = null;
    reviewState.editorOriginalContent = '';
    // Load files for editing
    loadEditorFiles();
    // Attach editor event listeners (only once)
    if (!window._curatorEditorListenersAttached) {
        attachEditorListeners();
        window._curatorEditorListenersAttached = true;
    }
}

async function loadEditorFiles() {
    const container = document.getElementById('curator-editor-files');
    if (!container) return;
    container.replaceChildren(createElement('div', 'curator-muted', 'Loading files...', {
        style: 'padding:1rem;'
    }));
    
    if (!reviewState.review || !reviewState.review.files) {
        container.replaceChildren(createElement('div', 'curator-muted', 'No files in this review.', {
            style: 'padding:1rem;'
        }));
        return;
    }
    
    // Initialize editorFiles with minimal info - content loaded lazily on demand
    reviewState.editorFiles = reviewState.review.files.map(file => ({
        path: file.path,
        content: '',
        blob_sha: '',
        originalContent: '',
        dirty: false,
        loaded: false,
        error: null,
    }));
    
    // Render file list immediately
    renderEditorFileList();
    
    // Select first file by default (will trigger lazy load)
    if (reviewState.editorFiles.length > 0) {
        selectEditorFile(0);
    }
}

async function loadEditorFileContent(index) {
    const file = reviewState.editorFiles[index];
    if (file.loaded || file.error) return; // Already loaded or failed
    
    try {
        const params = new URLSearchParams();
        params.append('path', file.path);
        if (reviewState.headSha) params.append('ref', reviewState.headSha);
        const res = await getJson(`jobs/${encodeURIComponent(reviewState.jobId)}/file?${params.toString()}`);
        file.content = res.content || '';
        file.blob_sha = res.blob_sha || '';
        file.originalContent = res.content || '';
        file.loaded = true;
        
        // If this is the currently selected file, update textarea
        if (index === reviewState.editorCurrentFile) {
            const textarea = document.getElementById('curator-editor-textarea');
            if (textarea) {
                textarea.value = file.content;
                updateLineNumbers();
                updateDiffPreview();
            }
        }
    } catch (err) {
        file.error = err.message;
        file.loaded = true; // Mark as loaded to avoid retry loops
        // If this is the currently selected file, show error
        if (index === reviewState.editorCurrentFile) {
            const textarea = document.getElementById('curator-editor-textarea');
            if (textarea) {
                textarea.value = '';
                textarea.disabled = true;
                textarea.placeholder = 'Failed to load: ' + err.message;
            }
            updateLineNumbers();
            updateDiffPreview();
        }
    }
    
    // Update file list item to show error state if needed
    renderEditorFileList();
}

function renderEditorFileList() {
    const container = document.getElementById('curator-editor-files');
    if (!container) return;
    container.replaceChildren();
    
    reviewState.editorFiles.forEach((file, index) => {
        const item = createElement('button', `curator-editor-file-item ${index === reviewState.editorCurrentFile ? 'active' : ''}`, '', {
            dataset: { index: String(index) },
            attributes: { type: 'button', style: 'width:100%; text-align:left; padding:0.5rem 0.75rem; border-radius:6px; background:none; border:none; color:#e2e8f0; font-family:ui-monospace,monospace; font-size:0.8rem; cursor:pointer; display:block; box-sizing:border-box;' }
        });
        item.style.marginBottom = '0.25rem';
        const pathSpan = createElement('span', null, file.path);
        if (index === reviewState.editorCurrentFile) {
            item.style.background = 'rgba(99,102,241,0.2)';
            item.style.border = '1px solid rgba(99,102,241,0.3)';
        }
        item.onmouseover = () => {
            if (index !== reviewState.editorCurrentFile) {
                item.style.background = 'rgba(148,163,184,0.1)';
            }
        };
        item.onmouseout = () => {
            if (index !== reviewState.editorCurrentFile) {
                item.style.background = 'none';
                item.style.border = 'none';
            }
        };
        item.onclick = () => selectEditorFile(index);
        item.appendChild(pathSpan);
        container.appendChild(item);
    });
}

function selectEditorFile(index) {
    if (index < 0 || index >= reviewState.editorFiles.length) return;
    
    // Persist current file's content before switching
    if (reviewState.editorCurrentFile !== null && 
        reviewState.editorCurrentFile < reviewState.editorFiles.length) {
        const currentFile = reviewState.editorFiles[reviewState.editorCurrentFile];
        const textarea = document.getElementById('curator-editor-textarea');
        if (textarea) {
            currentFile.content = textarea.value;
        }
    }
    
    const file = reviewState.editorFiles[index];
    reviewState.editorCurrentFile = index;
    reviewState.editorOriginalContent = file.originalContent;
    
    // Update file list active state and dirty/error indicators
    document.querySelectorAll('.curator-editor-file-item').forEach((item, i) => {
        const fileItem = reviewState.editorFiles[i];
        if (i === index) {
            item.classList.add('active');
            item.style.background = fileItem.error ? 'rgba(239,68,68,0.2)' : 'rgba(99,102,241,0.2)';
            item.style.border = fileItem.error ? '1px solid rgba(239,68,68,0.3)' : '1px solid rgba(99,102,241,0.3)';
        } else {
            item.classList.remove('active');
            if (fileItem.error) {
                item.style.background = 'rgba(239,68,68,0.1)';
                item.style.border = '1px solid rgba(239,68,68,0.2)';
            } else if (fileItem.dirty) {
                item.style.background = 'rgba(34,197,94,0.1)';
                item.style.border = '1px solid rgba(34,197,94,0.3)';
            } else {
                item.style.background = 'none';
                item.style.border = 'none';
            }
        }
        // Add dirty indicator dot
        let indicator = item.querySelector('.curator-dirty-indicator');
        if (fileItem.dirty) {
            if (!indicator) {
                indicator = createElement('span', 'curator-dirty-indicator', ' \u2022', {
                    style: 'color:#4ade80; margin-left:0.5rem;'
                });
                item.appendChild(indicator);
            }
        } else if (indicator) {
            indicator.remove();
        }
        // Add error indicator
        let errorIndicator = item.querySelector('.curator-error-indicator');
        if (fileItem.error) {
            if (!errorIndicator) {
                errorIndicator = createElement('span', 'curator-error-indicator', ' \u26A0', {
                    style: 'color:#f87171; margin-left:0.5rem;'
                });
                item.appendChild(errorIndicator);
            }
        } else if (errorIndicator) {
            errorIndicator.remove();
        }
    });
    
    // Update current file label
    const currentFileEl = document.getElementById('curator-editor-current-file');
    if (currentFileEl) currentFileEl.textContent = file.path;
    
    // Update textarea
    const textarea = document.getElementById('curator-editor-textarea');
    if (textarea) {
        if (file.error) {
            textarea.value = '';
            textarea.disabled = true;
            textarea.placeholder = 'Cannot edit: ' + file.error;
        } else {
            textarea.disabled = false;
            textarea.placeholder = '';
            textarea.value = file.content;
        }
        updateLineNumbers();
    }
    
    // Trigger lazy load if not loaded yet
    if (!file.loaded && !file.error) {
        loadEditorFileContent(index);
    }
    
    // Update diff preview
    updateDiffPreview();
}

function updateLineNumbers() {
    const textarea = document.getElementById('curator-editor-textarea');
    const lineNumbersEl = document.getElementById('curator-editor-line-numbers');
    if (!textarea || !lineNumbersEl) return;
    
    const lines = textarea.value.split('\n');
    const lineHeight = 1.6; // em
    // Simple approach: just show line numbers
    lineNumbersEl.replaceChildren(...lines.map((_, i) => createElement('div', null, String(i + 1), {
        style: 'height:' + lineHeight + 'em; line-height:' + lineHeight + 'em; padding-right:0.5rem;'
    })));
}

function updateDiffPreview() {
    const diffEl = document.getElementById('curator-editor-diff');
    const diffContentEl = document.getElementById('curator-editor-diff-content');
    const showDiffCheckbox = document.getElementById('curator-editor-show-diff');
    const textarea = document.getElementById('curator-editor-textarea');
    
    if (!diffEl || !diffContentEl || !showDiffCheckbox || !textarea) return;
    
    if (showDiffCheckbox.checked) {
        diffEl.classList.remove('d-none');
        const original = reviewState.editorOriginalContent;
        const current = textarea.value;
        const diffLines = computeDiff(original, current);
        diffContentEl.replaceChildren(renderDiff(diffLines));
    } else {
        diffEl.classList.add('d-none');
    }
}

// Proper LCS-based line diff with size limit
const COMPUTE_DIFF_MAX_LINES = 5000;

function computeDiff(oldText, newText) {
    const oldLines = oldText.split('\n');
    const newLines = newText.split('\n');
    
    // Size limit
    if (oldLines.length > COMPUTE_DIFF_MAX_LINES || newLines.length > COMPUTE_DIFF_MAX_LINES) {
        return [{ type: 'error', text: 'Diff too large to display (max ' + COMPUTE_DIFF_MAX_LINES + ' lines)' }];
    }
    
    // Build LCS table
    const m = oldLines.length;
    const n = newLines.length;
    const dp = Array(m + 1).fill(null).map(() => Array(n + 1).fill(0));
    
    for (let i = 1; i <= m; i++) {
        for (let j = 1; j <= n; j++) {
            if (oldLines[i - 1] === newLines[j - 1]) {
                dp[i][j] = dp[i - 1][j - 1] + 1;
            } else {
                dp[i][j] = Math.max(dp[i - 1][j], dp[i][j - 1]);
            }
        }
    }
    
    // Reconstruct the diff
    const result = [];
    let i = m, j = n;
    
    while (i > 0 || j > 0) {
        if (i > 0 && j > 0 && oldLines[i - 1] === newLines[j - 1]) {
            // Common line
            result.unshift({ type: 'context', text: oldLines[i - 1] });
            i--;
            j--;
        } else if (j > 0 && (i === 0 || dp[i][j - 1] >= dp[i - 1][j])) {
            // Added line
            result.unshift({ type: 'add', text: newLines[j - 1] });
            j--;
        } else if (i > 0) {
            // Removed line
            result.unshift({ type: 'del', text: oldLines[i - 1] });
            i--;
        }
    }
    
    return result.length > 0 ? result : [{ type: 'context', text: 'No changes' }];
}

function renderDiff(diffLines) {
    const container = createElement('div');
    diffLines.forEach(line => {
        const lineEl = createElement('div');
        lineEl.style.fontFamily = 'ui-monospace,monospace';
        lineEl.style.fontSize = '0.75rem';
        lineEl.style.lineHeight = '1.6';
        if (line.type === 'context') {
            lineEl.style.color = '#64748b';
            lineEl.textContent = '  ' + line.text;
        } else if (line.type === 'add') {
            lineEl.style.color = '#4ade80';
            lineEl.style.background = 'rgba(34,197,94,0.1)';
            lineEl.textContent = '+ ' + line.text;
        } else if (line.type === 'del') {
            lineEl.style.color = '#f87171';
            lineEl.style.background = 'rgba(239,68,68,0.1)';
            lineEl.textContent = '- ' + line.text;
        } else if (line.type === 'error') {
            lineEl.className = 'curator-muted';
            lineEl.textContent = line.text;
        }
        container.appendChild(lineEl);
    });
    return container;
}

// Export for node tests
if (typeof module !== 'undefined' && module.exports) {
    module.exports.computeDiff = computeDiff;
    module.exports.COMPUTE_DIFF_MAX_LINES = COMPUTE_DIFF_MAX_LINES;
    module.exports.renderDiff = renderDiff;
}

function attachEditorListeners() {
    const modal = document.getElementById('curator-editor-modal');
    const textarea = document.getElementById('curator-editor-textarea');
    const showDiffCheckbox = document.getElementById('curator-editor-show-diff');
    const saveBtn = document.getElementById('curator-editor-save');
    const closeBtn = document.getElementById('curator-editor-close');
    const statusEl = document.getElementById('curator-editor-status');
    
    // Track unsaved changes
    let hasUnsavedChanges = false;
    
    function checkUnsavedChanges() {
        if (reviewState.editorCurrentFile !== null && 
            reviewState.editorCurrentFile < reviewState.editorFiles.length) {
            const file = reviewState.editorFiles[reviewState.editorCurrentFile];
            hasUnsavedChanges = textarea.value !== file.originalContent;
        } else {
            hasUnsavedChanges = false;
        }
    }
    
    // Close modal with unsaved changes check (in-page confirm, no browser dialog)
    function showCloseConfirm() {
        return new Promise((resolve) => {
            const panel = createElement('div', 'curator-editor-confirm-panel d-none');
            panel.setAttribute('role', 'dialog');
            panel.setAttribute('aria-modal', 'true');
            
            const title = createElement('h3', null, 'Discard unsaved changes?');
            const msg = createElement('p', 'curator-muted', 'You have unsaved changes. Discard them and close the editor?');
            
            const actions = createElement('div', 'curator-verdict-actions');
            const confirmBtn = createElement('button', 'btn btn-danger', 'Discard and Close', {
                attributes: { type: 'button' }
            });
            confirmBtn.style.minWidth = '140px';
            confirmBtn.style.minHeight = '44px';
            
            const cancelBtn = createElement('button', 'btn btn-secondary', 'Keep Editing', {
                attributes: { type: 'button' }
            });
            cancelBtn.style.minWidth = '140px';
            cancelBtn.style.minHeight = '44px';
            
            actions.append(cancelBtn, confirmBtn);
            panel.append(title, msg, actions);
            
            document.body.appendChild(panel);
            panel.classList.remove('d-none');
            confirmBtn.focus();
            
            const cleanup = () => {
                panel.classList.add('d-none');
                setTimeout(() => panel.remove(), 150);
            };
            
            confirmBtn.onclick = () => {
                cleanup();
                resolve(true);
            };
            
            cancelBtn.onclick = () => {
                cleanup();
                resolve(false);
            };
            
            const handleEscape = (e) => {
                if (e.key === 'Escape') {
                    cleanup();
                    document.removeEventListener('keydown', handleEscape);
                    resolve(false);
                }
            };
            document.addEventListener('keydown', handleEscape);
        });
    }
    
    const closeModal = async () => {
        if (hasUnsavedChanges) {
            const confirmed = await showCloseConfirm();
            if (!confirmed) return;
        }
        modal.classList.add('d-none');
        hasUnsavedChanges = false;
    };
    
    closeBtn.onclick = closeModal;
    modal.onclick = (e) => {
        if (e.target === modal) closeModal();
    };
    
    // Escape key to close (added once)
    if (!window._curatorEditorEscapeListenerAttached) {
        document.addEventListener('keydown', (e) => {
            if (e.key === 'Escape' && !modal.classList.contains('d-none')) {
                closeModal();
            }
        });
        window._curatorEditorEscapeListenerAttached = true;
    }
    
    // Tab key support in textarea
    textarea.addEventListener('keydown', (e) => {
        if (e.key === 'Tab') {
            e.preventDefault();
            const start = textarea.selectionStart;
            const end = textarea.selectionEnd;
            const value = textarea.value;
            textarea.value = value.substring(0, start) + '    ' + value.substring(end);
            textarea.selectionStart = textarea.selectionEnd = start + 4;
            updateLineNumbers();
            updateDiffPreview();
        }
    });
    
    // Update line numbers and diff on input
    textarea.addEventListener('input', () => {
        updateLineNumbers();
        updateDiffPreview();
        checkUnsavedChanges();
        // Mark current file as dirty
        if (reviewState.editorCurrentFile !== null && 
            reviewState.editorCurrentFile < reviewState.editorFiles.length) {
            const file = reviewState.editorFiles[reviewState.editorCurrentFile];
            file.dirty = textarea.value !== file.originalContent;
            // Update dirty indicator in file list
            const item = document.querySelector(`.curator-editor-file-item[data-index="${reviewState.editorCurrentFile}"]`);
            if (item) {
                let indicator = item.querySelector('.curator-dirty-indicator');
                if (file.dirty) {
                    if (!indicator) {
                        indicator = createElement('span', 'curator-dirty-indicator', ' \u2022', {
                            style: 'color:#4ade80; margin-left:0.5rem;'
                        });
                        item.appendChild(indicator);
                    }
                    item.style.background = 'rgba(34,197,94,0.1)';
                    item.style.border = '1px solid rgba(34,197,94,0.3)';
                } else if (indicator) {
                    indicator.remove();
                    item.style.background = 'none';
                    item.style.border = 'none';
                }
            }
        }
    });
    
    // Scroll sync for line numbers
    textarea.addEventListener('scroll', () => {
        const lineNumbersEl = document.getElementById('curator-editor-line-numbers');
        if (lineNumbersEl) {
            lineNumbersEl.scrollTop = textarea.scrollTop;
        }
    });
    
    // Show/hide diff
    showDiffCheckbox.addEventListener('change', updateDiffPreview);
    
    // Save button
    saveBtn.onclick = async () => {
        await saveEditorFile();
        checkUnsavedChanges();
    };
    
    // Initial check
    checkUnsavedChanges();
}

async function saveEditorFile() {
    const statusEl = document.getElementById('curator-editor-status');
    const saveBtn = document.getElementById('curator-editor-save');
    const textarea = document.getElementById('curator-editor-textarea');
    
    // Persist current file's content from textarea
    if (reviewState.editorCurrentFile !== null && 
        reviewState.editorCurrentFile < reviewState.editorFiles.length) {
        const currentFile = reviewState.editorFiles[reviewState.editorCurrentFile];
        currentFile.content = textarea.value;
    }
    
    // Collect all changed files
    const changedFiles = reviewState.editorFiles
        .filter(f => f.content !== f.originalContent && !f.error)
        .map(f => ({
            path: f.path,
            content: f.content,
            blob_sha: f.blob_sha || null,
        }));
    
    if (changedFiles.length === 0) {
        if (statusEl) statusEl.replaceChildren(createElement('span', 'curator-muted', 'No changes to save'));
        return;
    }
    
    // Get or create idempotency key for this save operation
    if (!reviewState.editorIdempotencyKey) {
        reviewState.editorIdempotencyKey = `${reviewState.jobId}-edit-${crypto.randomUUID()}`;
    }
    
    // Default message, user can edit it in the future if we add a message input
    const message = 'Manual change from code review';
    
    saveBtn.disabled = true;
    saveBtn.textContent = 'Saving...';
    if (statusEl) statusEl.replaceChildren(createElement('span', 'curator-muted', 'Saving...'));
    
    try {
        const response = await postJson(`jobs/${encodeURIComponent(reviewState.jobId)}/edits`, {
            files: changedFiles,
            message,
            head_sha: reviewState.headSha,
            idempotency_key: reviewState.editorIdempotencyKey,
        });
        
        // Update head_sha from response
        if (response.head_sha) {
            reviewState.headSha = response.head_sha;
        }
        
        // Update blob_sha for each saved file from response
        if (response.files && Array.isArray(response.files)) {
            for (const savedFile of response.files) {
                const idx = reviewState.editorFiles.findIndex(f => f.path === savedFile.path);
                if (idx >= 0 && savedFile.blob_sha) {
                    reviewState.editorFiles[idx].blob_sha = savedFile.blob_sha;
                }
            }
        }
        
        // Show warnings if present
        if (response.warnings && Array.isArray(response.warnings) && response.warnings.length > 0) {
            const warningsContainer = createElement('div', 'curator-editor-warnings');
            response.warnings.forEach(w => {
                const warningEl = createElement('div', 'curator-warning', 
                    `${w.path}${w.line ? ':' + w.line : ''}: ${w.text}`, {
                        style: 'margin-top:0.25rem; font-size:0.75rem;'
                    });
                warningsContainer.appendChild(warningEl);
            });
            if (statusEl) {
                statusEl.replaceChildren(
                    createElement('span', null, 'Saved successfully', { style: 'color:#4ade80;' }),
                    warningsContainer
                );
            }
        } else {
            if (statusEl) statusEl.replaceChildren(createElement('span', null, 'Saved successfully', {
                style: 'color:#4ade80;'
            }));
        }
        
        // Update local state for all changed files
        for (const f of changedFiles) {
            const idx = reviewState.editorFiles.findIndex(ef => ef.path === f.path);
            if (idx >= 0) {
                reviewState.editorFiles[idx].content = f.content;
                reviewState.editorFiles[idx].originalContent = f.content;
                reviewState.editorFiles[idx].dirty = false;
            }
        }
        if (reviewState.editorCurrentFile !== null) {
            reviewState.editorOriginalContent = reviewState.editorFiles[reviewState.editorCurrentFile].originalContent;
        }
        
        saveBtn.textContent = 'Save Changes';
        saveBtn.disabled = false;
        
        // Clear idempotency key on success
        delete reviewState.editorIdempotencyKey;
        
        // Close modal after a short delay
        setTimeout(() => {
            const modal = document.getElementById('curator-editor-modal');
            if (modal) modal.classList.add('d-none');
        }, 1000);
        
        // Reload review to reflect changes
        await loadReview();
        
    } catch (err) {
        // Handle different 409 error types
        if (err.status === 409 && err.data) {
            const errorType = err.data.error;
            
            if (errorType === 'stale') {
                // Another file was changed - reload and retry with new head_sha
                const newHeadSha = err.data.head_sha;
                if (newHeadSha) {
                    reviewState.headSha = newHeadSha;
                }
                if (statusEl) statusEl.replaceChildren(createElement('span', 'curator-error', 
                    'Another file was modified. Reloading with latest changes...'));
                await loadReview();
                // Reopen editor with new state
                setTimeout(() => openEditor(), 500);
                return;
            } else if (errorType === 'uncommitted') {
                // Uncommitted changes in working tree
                const path = err.data.path || 'unknown file';
                if (statusEl) statusEl.replaceChildren(createElement('span', 'curator-error', 
                    `Cannot save: ${path} has uncommitted changes. Commit or stash first.`));
            } else if (errorType === 'running') {
                // Job is still running
                if (statusEl) statusEl.replaceChildren(createElement('span', 'curator-error', 
                    'Cannot save while job is running. Wait for completion.'));
            } else if (err.data.blob_sha) {
                // Conflict on specific file - blob_sha mismatch
                await handleBlobConflict(err, file, textarea, statusEl, saveBtn);
                return;
            } else {
                if (statusEl) statusEl.replaceChildren(createElement('span', 'curator-error', 
                    'Save conflict: ' + (err.data.detail || err.message)));
            }
        } else if (err.status === 422 && err.data) {
            // Validation error - show detail
            if (statusEl) statusEl.replaceChildren(createElement('span', 'curator-error', 
                'Validation error: ' + (err.data.detail || err.data.error || err.message)));
        } else {
            if (statusEl) statusEl.replaceChildren(createElement('span', 'curator-error', 'Save failed: ' + err.message));
        }
        saveBtn.textContent = 'Save Changes';
        saveBtn.disabled = false;
    }
}

async function handleBlobConflict(err, file, textarea, statusEl, saveBtn) {
    // Load the current file at HEAD (omit ref entirely to get current HEAD)
    try {
        const params = new URLSearchParams();
        params.append('path', file.path);
        // Omit ref param entirely to get current HEAD
        const res = await getJson(`jobs/${encodeURIComponent(reviewState.jobId)}/file?${params.toString()}`);
        const serverContent = res.content || '';
        const serverBlobSha = res.blob_sha || '';
        
        const userContent = textarea.value;
        
        if (statusEl) {
            // Build conflict resolution UI using DOM
            statusEl.replaceChildren();
            
            const errorText = createElement('span', 'curator-error', 'File was modified by another process. ');
            statusEl.appendChild(errorText);
            
            // Show diff between server version and user version
            const diffContainer = createElement('div', 'curator-conflict-diff', null, {
                style: 'margin-top:0.5rem; max-height:200px; overflow:auto; font-family:ui-monospace,monospace; font-size:0.75rem; background:#1e293b; border-radius:4px; padding:0.5rem;'
            });
            const diffLines = computeDiff(serverContent, userContent);
            diffContainer.appendChild(renderDiff(diffLines));
            statusEl.appendChild(diffContainer);
            
            // Action buttons
            const actionsDiv = createElement('div', 'curator-conflict-actions', null, {
                style: 'margin-top:0.5rem; display:flex; gap:0.5rem; flex-wrap:wrap;'
            });
            
            // Save anyway button (replaces newer version)
            const saveAnywayBtn = createElement('button', 'btn btn-danger', 'Save Anyway (Replace Newer Version)', {
                attributes: { type: 'button' },
                style: 'min-width:140px; min-height:44px;'
            });
            saveAnywayBtn.onclick = async () => {
                saveBtn.disabled = true;
                saveBtn.textContent = 'Saving...';
                if (statusEl) statusEl.replaceChildren(createElement('span', 'curator-muted', 'Saving...'));
                try {
                    // Use the NEW head_sha from the conflict response (err.data.head_sha) or current reviewState.headSha
                    const headShaForRetry = err.data.head_sha || reviewState.headSha;
                    await postJson(`jobs/${encodeURIComponent(reviewState.jobId)}/edits`, {
                        files: [{
                            path: file.path,
                            content: userContent,
                            blob_sha: serverBlobSha, // Use the NEW blob_sha from server
                        }],
                        message: 'Manual change from code review (forced)',
                        head_sha: headShaForRetry,
                        idempotency_key: reviewState.editorIdempotencyKey,
                    });
                    // Update local state
                    file.content = userContent;
                    file.blob_sha = serverBlobSha;
                    file.originalContent = userContent;
                    reviewState.editorOriginalContent = userContent;
                    if (err.data.head_sha) reviewState.headSha = err.data.head_sha;
                    if (statusEl) statusEl.replaceChildren(createElement('span', 'curator-error', 'Saved - replaced newer version'));
                    saveBtn.textContent = 'Save Changes';
                    saveBtn.disabled = false;
                    delete reviewState.editorIdempotencyKey;
                    setTimeout(() => {
                        const modal = document.getElementById('curator-editor-modal');
                        if (modal) modal.classList.add('d-none');
                    }, 1000);
                    await loadReview();
                } catch (e) {
                    if (statusEl) statusEl.replaceChildren(createElement('span', 'curator-error', 'Save failed: ' + e.message));
                    saveBtn.textContent = 'Save Changes';
                    saveBtn.disabled = false;
                }
            };
            
            // Copy my text button
            const copyBtn = createElement('button', 'btn btn-secondary', 'Copy My Text', {
                attributes: { type: 'button' },
                style: 'min-width:140px; min-height:44px;'
            });
            copyBtn.onclick = () => {
                navigator.clipboard.writeText(userContent).then(() => {
                    if (statusEl) statusEl.replaceChildren(createElement('span', 'curator-error', 'Your version copied to clipboard'));
                }).catch(() => {
                    if (statusEl) statusEl.replaceChildren(createElement('span', 'curator-error', 'Failed to copy'));
                });
            };
            
            // Use newer file button
            const useNewerBtn = createElement('button', 'btn btn-secondary', 'Use Newer File', {
                attributes: { type: 'button' },
                style: 'min-width:140px; min-height:44px;'
            });
            useNewerBtn.onclick = () => {
                textarea.value = serverContent;
                file.content = serverContent;
                file.blob_sha = serverBlobSha;
                file.originalContent = serverContent;
                reviewState.editorOriginalContent = serverContent;
                updateLineNumbers();
                updateDiffPreview();
                file.dirty = false;
                // Update dirty indicator
                const item = document.querySelector(`.curator-editor-file-item[data-index="${reviewState.editorCurrentFile}"]`);
                if (item) {
                    const indicator = item.querySelector('.curator-dirty-indicator');
                    if (indicator) indicator.remove();
                    item.style.background = 'none';
                    item.style.border = 'none';
                }
                if (statusEl) statusEl.replaceChildren(createElement('span', 'curator-error', 'Loaded newer file - your changes discarded'));
            };
            
            actionsDiv.append(saveAnywayBtn, copyBtn, useNewerBtn);
            statusEl.appendChild(actionsDiv);
            
        }
    } catch (e) {
        if (statusEl) statusEl.replaceChildren(createElement('span', 'curator-error', 'Failed to load server version: ' + e.message));
    }
}

async function loadReview() {
    if (!reviewState.jobId) return;
    showLoading(true);
    setStatus('Loading review...');
    try {
        const [reviewRes, commentsRes] = await Promise.all([
            getJson(`jobs/${encodeURIComponent(reviewState.jobId)}/diff`),
            getJson(`jobs/${encodeURIComponent(reviewState.jobId)}/comments`),
        ]);
        reviewState.review = reviewRes;
        reviewState.headSha = reviewRes.head_sha;
        reviewState.comments = commentsRes.comments || [];
        loadDrafts();
        loadViewedFiles();
        renderTabs();
        renderTabContent();
        renderVerdictBar();
        // Populate header
        populateHeader(reviewRes);
        setStatus('');
    } catch (err) {
        setStatus('Failed to load review: ' + err.message, true);
    } finally {
        showLoading(false);
    }
}

function populateHeader(review) {
    const meta = document.getElementById('curator-review-job-meta');
    if (meta) {
        meta.textContent = `${review.title || ''} • ${review.kind || ''} • ${review.branch || ''} • ${relTime(review.updated_at)}`;
    }
    const brief = document.getElementById('curator-review-brief-text');
    const briefContainer = document.getElementById('curator-review-job-brief');
    if (brief && review.brief) {
        brief.textContent = review.brief;
        briefContainer.classList.remove('d-none');
    } else {
        // Show placeholder when no brief available
        if (brief) {
            brief.textContent = 'No brief available - add a brief via the curator API';
            briefContainer.classList.remove('d-none');
        }
    }
}

function switchTab(tabId) {
    reviewState.activeTab = tabId;
    renderTabs();
    renderTabContent();
}

// Build the "Needs your review" list item for the curator header/badge.
// Pure function that returns HTML string (no DOM dependency) for testability.
function buildReviewQueueItem(review) {
    const id = escapeHtml(review.job_id);
    const title = escapeHtml((review.title || '').trim() || review.job_id);
    const why = escapeHtml(review.why || '');
    const question = escapeHtml(review.question || '');
    const size = `+${review.additions || 0} -${review.deletions || 0}`;
    const age = review.updated_at ? relTime(review.updated_at) : '';
    return `<button type="button" class="curator-review-queue-item" data-review-job="${id}" title="${why}">
        <div class="curator-review-queue-title">${title}</div>
        <div class="curator-review-queue-why">${why}</div>
        <div class="curator-review-queue-question">${question}</div>
        <div class="curator-review-queue-meta">${size} • ${age}</div>
    </button>`;
}

// Create a review queue item as a DOM element (for browser rendering without innerHTML)
function createReviewQueueItemElement(review) {
    const id = escapeHtml(review.job_id);
    const title = escapeHtml((review.title || '').trim() || review.job_id);
    const why = escapeHtml(review.why || '');
    const question = escapeHtml(review.question || '');
    const size = `+${review.additions || 0} -${review.deletions || 0}`;
    const age = review.updated_at ? relTime(review.updated_at) : '';
    
    const btn = createElement('button', 'curator-review-queue-item', null, {
        dataset: { reviewJob: id },
        attributes: { type: 'button', title: why }
    });
    
    const titleDiv = createElement('div', 'curator-review-queue-title', title);
    const whyDiv = createElement('div', 'curator-review-queue-why', why);
    const questionDiv = createElement('div', 'curator-review-queue-question', question);
    const metaDiv = createElement('div', 'curator-review-queue-meta', `${size} • ${age}`);
    
    btn.append(titleDiv, whyDiv, questionDiv, metaDiv);
    return btn;
}

// Show empty state in the curator review queue when no reviews are waiting.
function showReviewQueueEmptyState(container) {
    container.replaceChildren();
    container.classList.add('d-none');
    const empty = createElement('div', 'curator-review-queue-empty', 'Nothing needs you');
    container.appendChild(empty);
}

function renderReviewQueue(reviews) {
    const container = document.getElementById('curator-review-queue');
    if (!container) return;
    const waiting = reviews.filter(r => r.state === 'waiting' || r.state === 'needs_human');
    if (!waiting.length) {
        showReviewQueueEmptyState(container);
        return;
    }
    container.classList.remove('d-none');
    
    // Build using DOM elements
    const header = createElement('div', 'curator-review-queue-header', `Needs your review (${waiting.length})`);
    const list = createElement('div', 'curator-review-queue-list');
    waiting.forEach(review => {
        list.appendChild(createReviewQueueItemElement(review));
    });
    
    container.replaceChildren(header, list);
    
    // Attach click handlers
    container.querySelectorAll('[data-review-job]').forEach(btn => {
        btn.onclick = () => {
            const jobId = btn.dataset.reviewJob;
            showReviewPage(jobId);
        };
    });
}

// Show the review page, hide the curator main view.
function showReviewPage(jobId) {
    const curatorView = document.getElementById('view-curator');
    const reviewView = document.getElementById('view-curator-review');
    if (curatorView) curatorView.classList.add('d-none');
    if (reviewView) reviewView.classList.remove('d-none');
    // Update URL for deep linking
    history.pushState({ jobId }, '', `/curator/review/${jobId}`);
    // Mark Curator tab as active in the main tab bar
    if (typeof window !== 'undefined') {
        const tabBtnCurator = document.getElementById('tab-btn-curator');
        if (tabBtnCurator) tabBtnCurator.classList.add('active');
        // Scroll to top
        window.scrollTo(0, 0);
        // Focus on the review title
        const reviewTitle = document.querySelector('.curator-review-title');
        if (reviewTitle) reviewTitle.focus();
    }
    initReviewPage(jobId);
}

// Show the curator main view, hide the review page.
function showCuratorView() {
    const curatorView = document.getElementById('view-curator');
    const reviewView = document.getElementById('view-curator-review');
    if (reviewView) reviewView.classList.add('d-none');
    if (curatorView) curatorView.classList.remove('d-none');
    history.pushState({}, '', '/curator');
    reviewState.jobId = null;
    reviewState.review = null;
    reviewState.comments = [];
    reviewState.headSha = null;
    reviewState.viewedFiles.clear();
    reviewState.draftComments.clear();
}

// Handle browser back/forward
if (typeof window !== 'undefined') {
    window.addEventListener('popstate', (e) => {
        if (e.state && e.state.jobId) {
            showReviewPage(e.state.jobId);
        } else {
            showCuratorView();
        }
    });
    
    // Handle deep link on initial page load: /curator/review/<job_id>
    const match = window.location.pathname.match(/^\/curator\/review\/([^/]+)$/);
    if (match) {
        const jobId = match[1];
        // Wait for DOM to be ready
        if (document.readyState === 'loading') {
            document.addEventListener('DOMContentLoaded', () => showReviewPage(jobId));
        } else {
            showReviewPage(jobId);
        }
    }
}

// Initialize the review page for a given job ID.
function initReviewPage(jobId) {
    reviewState.jobId = jobId;
    reviewState.activeTab = 'changes';
    reviewState.review = null;
    reviewState.comments = [];
    reviewState.headSha = null;
    reviewState.viewedFiles.clear();
    reviewState.draftComments.clear();
    loadReview();
    // Tab click handlers
    const tabs = document.getElementById('curator-review-tabs');
    if (tabs) {
        tabs.onclick = (e) => {
            const btn = e.target.closest('[data-tab]');
            if (btn) switchTab(btn.dataset.tab);
        };
    }
    // Back button
    const backBtn = document.getElementById('curator-review-back');
    if (backBtn) {
        backBtn.onclick = showCuratorView;
    }
    // Keyboard navigation shortcuts (j/k for files, c for comment, ? for help)
    attachKeyboardNav();
}

// Attach keyboard navigation event listeners.
function attachKeyboardNav() {
    if (reviewState.keyboardNavAttached) return;
    document.addEventListener('keydown', handleKeyboardNav);
    reviewState.keyboardNavAttached = true;
}

function detachKeyboardNav() {
    if (reviewState.keyboardNavAttached) {
        document.removeEventListener('keydown', handleKeyboardNav);
        reviewState.keyboardNavAttached = false;
    }
}

function handleKeyboardNav(e) {
    // Only handle shortcuts when the review page is active
    if (!reviewState.jobId) return;

    const key = e.key;

    // j/k navigation between files in the changes tab
    if (reviewState.activeTab === 'changes') {
        const fileListItems = document.querySelectorAll('.curator-file-list-item');
        if (key === 'j') {
            e.preventDefault();
            // Find the currently active/focused item
            const focused = document.activeElement;
            let nextIndex = 0;
            if (focused && focused.classList.contains('curator-file-list-item')) {
                const currentIdx = Array.from(fileListItems).indexOf(focused);
                nextIndex = currentIdx + 1;
            } else {
                nextIndex = 0; // start from first
            }
            if (nextIndex < fileListItems.length) {
                fileListItems[nextIndex].focus();
            }
            return;
        }
        if (key === 'k') {
            e.preventDefault();
            const focused = document.activeElement;
            let nextIndex = 0;
            if (focused && focused.classList.contains('curator-file-list-item')) {
                const currentIdx = Array.from(fileListItems).indexOf(focused);
                nextIndex = currentIdx - 1;
            } else {
                nextIndex = fileListItems.length - 1; // start from last
            }
            if (nextIndex >= 0) {
                fileListItems[nextIndex].focus();
            }
            return;
        }
    }

    // c key: focus on comments (switch to conversation tab or focus comment area)
    if (key === 'c') {
        e.preventDefault();
        if (reviewState.activeTab === 'changes') {
            switchTab('conversation');
        } else {
            // Focus the first comment textarea if on conversation tab
            const firstTextarea = document.querySelector('.curator-comment-input');
            if (firstTextarea) firstTextarea.focus();
        }
        return;
    }

    // ? key: show keyboard shortcuts help
    if (key === '?') {
        e.preventDefault();
        showKeyboardHelp();
        return;
    }
}

function showKeyboardHelp() {
    const existing = document.getElementById('curator-keyboard-help');
    if (existing) {
        existing.remove();
        return;
    }
    const panel = createElement('div', 'curator-verdict-panel d-none', null, {
        role: 'dialog',
        'aria-modal': 'true'
    });
    panel.setAttribute('aria-labelledby', 'curator-verdict-title');
    const title = createElement('h3', 'curator-verdict-title', 'Keyboard Shortcuts');
    const shortcuts = createElement('div', 'curator-muted');
    shortcuts.innerHTML = [
        '<kbd>j</kbd>: Down (next file)',
        '<kbd>k</kbd>: Up (previous file)',
        '<kbd>c</kbd>: Comments / conversation',
        '<kbd>?</kbd>: This help'
    ].join('<br>');
    const actions = createElement('div', 'curator-verdict-actions');
    const closeBtn = createElement('button', 'btn btn-secondary', 'Close', {
        attributes: { type: 'button' }
    });
    closeBtn.style.minWidth = '80px';
    closeBtn.style.minHeight = '36px';
    actions.append(closeBtn);
    panel.append(title, shortcuts, actions);
    document.body.appendChild(panel);
    panel.classList.remove('d-none');

    const handleClose = () => {
        panel.classList.add('d-none');
        setTimeout(() => panel.remove(), 150);
    };
    closeBtn.onclick = handleClose;
    panel.addEventListener('click', (e) => {
        if (e.target === closeBtn || e.target === panel) handleClose();
    });
    const focusables = panel.querySelectorAll('button, [tabindex]');
    if (focusables.length > 0) focusables[0].focus();
}

// Export pure functions for node tests
if (typeof module !== 'undefined' && module.exports) {
    module.exports = {
        escapeHtml,
        formatDuration,
        relTime,
        reviewDecisionLabel,
        reviewDecisionClass,
        commentTypeClass,
        commentTypeLabel,
        severityClass,
        severityLabel,
        parseStructuredDiff,
        createReviewQueueItemElement,
        showVerdictPanel,
        computeDiff,
        COMPUTE_DIFF_MAX_LINES,
        renderDiff,
    };
}

if (typeof document !== 'undefined') {
    // Make functions available globally for inline handlers
    window.curatorReview = {
        initReviewPage,
        showReviewPage,
        showCuratorView,
        renderReviewQueue,
        loadReview,
    };
}

})();