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

function commentTypeClass(type) {
    if (type === 'human') return 'curator-comment-human';
    if (type === 'ai') return 'curator-comment-ai';
    if (type === 'system') return 'curator-comment-system';
    return 'curator-comment-unknown';
}

function commentTypeLabel(type) {
    if (type === 'human') return 'Human';
    if (type === 'ai') return 'AI finding';
    if (type === 'system') return 'System';
    return 'Unknown';
}

// Parse a unified diff and return an array of file diffs.
// Each file diff: { oldPath, newPath, hunks: [{ oldStart, oldLines, newStart, newLines, lines: [{ type, oldNum, newNum, content }] }] }
function parseDiff(diffText) {
    if (!diffText) return [];
    const files = [];
    const lines = diffText.split('\n');
    let i = 0;
    while (i < lines.length) {
        const line = lines[i];
        if (line.startsWith('diff --git ')) {
            // The next two lines should be --- a/... and +++ b/...
            let oldPath = '';
            let newPath = '';
            if (i + 1 < lines.length && lines[i + 1].startsWith('--- ')) {
                const m = lines[i + 1].match(/--- a\/(.*)/);
                if (m) oldPath = m[1];
            }
            if (i + 2 < lines.length && lines[i + 2].startsWith('+++ ')) {
                const m = lines[i + 2].match(/\+\+\+ b\/(.*)/);
                if (m) newPath = m[1];
            }
            i += 3; // skip diff --git, ---, +++
            const hunks = [];
            while (i < lines.length && !lines[i].startsWith('diff --git ')) {
                const hunkLine = lines[i];
                if (hunkLine.startsWith('@@')) {
                    const hunkMatch = hunkLine.match(/@@ -(\d+),?(\d*) \+(\d+),?(\d*) @@/);
                    if (hunkMatch) {
                        const oldStart = parseInt(hunkMatch[1], 10);
                        const oldLines = hunkMatch[2] ? parseInt(hunkMatch[2], 10) : 1;
                        const newStart = parseInt(hunkMatch[3], 10);
                        const newLines = hunkMatch[4] ? parseInt(hunkMatch[4], 10) : 1;
                        const hunkLines = [];
                        let oldNum = oldStart;
                        let newNum = newStart;
                        i++;
                        while (i < lines.length && !lines[i].startsWith('@@') && !lines[i].startsWith('diff --git ')) {
                            const contentLine = lines[i];
                            let type = 'context';
                            if (contentLine.startsWith('+')) {
                                type = 'add';
                                hunkLines.push({ type, oldNum: null, newNum, content: contentLine.slice(1) });
                                newNum++;
                            } else if (contentLine.startsWith('-')) {
                                type = 'remove';
                                hunkLines.push({ type, oldNum, newNum: null, content: contentLine.slice(1) });
                                oldNum++;
                            } else {
                                hunkLines.push({ type, oldNum, newNum, content: contentLine.slice(1) });
                                oldNum++;
                                newNum++;
                            }
                            i++;
                        }
                        hunks.push({ oldStart, oldLines, newStart, newLines, lines: hunkLines });
                        continue; // already incremented i
                    }
                }
                i++;
            }
            files.push({ oldPath, newPath, hunks });
        } else {
            i++;
        }
    }
    return files;
}

// Render a file diff as HTML with line numbers and comment anchors.
function renderFileDiff(fileDiff, commentsByLine) {
    const fileName = escapeHtml(fileDiff.newPath || fileDiff.oldPath || 'unknown');
    let html = `<div class="curator-diff-file" data-file="${escapeHtml(fileDiff.newPath || fileDiff.oldPath)}">
        <div class="curator-diff-file-header">${fileName}</div>
        <div class="curator-diff-hunks">`;
    fileDiff.hunks.forEach((hunk) => {
        html += `<div class="curator-diff-hunk">`;
        hunk.lines.forEach((line) => {
            const lineKey = `${fileDiff.newPath || fileDiff.oldPath}:${line.newNum || line.oldNum}`;
            const comments = commentsByLine[lineKey] || [];
            const hasComments = comments.length > 0;
            const lineClass = line.type === 'add' ? 'curator-diff-add' : (line.type === 'remove' ? 'curator-diff-remove' : '');
            const oldNum = line.oldNum != null ? `<span class="curator-diff-line-num curator-diff-old-num" data-line="${line.oldNum}">${line.oldNum}</span>` : '<span class="curator-diff-line-num curator-diff-old-num"></span>';
            const newNum = line.newNum != null ? `<span class="curator-diff-line-num curator-diff-new-num" data-line="${line.newNum}">${line.newNum}</span>` : '<span class="curator-diff-line-num curator-diff-new-num"></span>';
            const commentIcon = hasComments
                ? `<button type="button" class="curator-comment-toggle curator-comment-toggle-has" data-line-key="${escapeHtml(lineKey)}" aria-label="${comments.length} comment${comments.length === 1 ? '' : 's'}">💬</button>`
                : `<button type="button" class="curator-comment-toggle" data-line-key="${escapeHtml(lineKey)}" aria-label="Add comment">💬</button>`;
            const commentHtml = hasComments
                ? `<div class="curator-comment-thread d-none" data-line-key="${escapeHtml(lineKey)}">
                    ${comments.map(c => renderComment(c)).join('')}
                    <form class="curator-comment-form" data-line-key="${escapeHtml(lineKey)}">
                        <textarea class="curator-comment-input" placeholder="Add a comment..." maxlength="2000" aria-label="Comment"></textarea>
                        <div class="curator-comment-form-actions">
                            <button type="submit" class="btn btn-primary btn-sm">Comment</button>
                            <button type="button" class="btn btn-secondary btn-sm curator-comment-cancel">Cancel</button>
                        </div>
                    </form>
                  </div>`
                : `<div class="curator-comment-thread d-none" data-line-key="${escapeHtml(lineKey)}">
                    <form class="curator-comment-form" data-line-key="${escapeHtml(lineKey)}">
                        <textarea class="curator-comment-input" placeholder="Add a comment..." maxlength="2000" aria-label="Comment"></textarea>
                        <div class="curator-comment-form-actions">
                            <button type="submit" class="btn btn-primary btn-sm">Comment</button>
                            <button type="button" class="btn btn-secondary btn-sm curator-comment-cancel">Cancel</button>
                        </div>
                    </form>
                  </div>`;
            html += `<div class="curator-diff-line ${lineClass}" data-line-key="${escapeHtml(lineKey)}">
                <div class="curator-diff-line-gutter">
                    ${oldNum}
                    ${newNum}
                    ${commentIcon}
                </div>
                <div class="curator-diff-line-content"><span class="curator-diff-line-prefix">${line.type === 'add' ? '+' : (line.type === 'remove' ? '-' : ' ')}</span><span class="curator-diff-line-text">${escapeHtml(line.content)}</span></div>
                ${commentHtml}
            </div>`;
        });
        html += `</div>`;
    });
    html += `</div></div>`;
    return html;
}

function renderComment(comment) {
    const typeClass = commentTypeClass(comment.type);
    const typeLabel = commentTypeLabel(comment.type);
    const time = relTime(comment.created_at);
    const author = escapeHtml(comment.author || 'Unknown');
    const body = escapeHtml(comment.body || '');
    return `<div class="curator-comment ${typeClass}" data-comment-id="${escapeHtml(comment.id)}">
        <div class="curator-comment-header">
            <span class="curator-comment-type">${typeLabel}</span>
            <span class="curator-comment-author">${author}</span>
            <span class="curator-comment-time">${time}</span>
        </div>
        <div class="curator-comment-body">${body}</div>
    </div>`;
}

// Render the Changes tab: diff with inline comments.
function renderChangesTab(review, commentsByLine) {
    if (!review || !review.diff) {
        return `<div class="curator-empty">No diff available for this review.</div>`;
    }
    const files = parseDiff(review.diff);
    if (!files.length) {
        return `<div class="curator-empty">No changes in this review.</div>`;
    }
    return files.map(f => renderFileDiff(f, commentsByLine)).join('');
}

// Render the Commits tab: list of commits with details.
function renderCommitsTab(review) {
    if (!review || !review.commits || !review.commits.length) {
        return `<div class="curator-empty">No commits in this review.</div>`;
    }
    return `<div class="curator-commits-list">${review.commits.map(commit => `
        <div class="curator-commit-item">
            <div class="curator-commit-header">
                <code class="curator-commit-sha">${escapeHtml(commit.sha.slice(0, 12))}</code>
                <span class="curator-commit-subject">${escapeHtml(commit.subject || '')}</span>
            </div>
            <div class="curator-commit-meta">
                <span class="curator-commit-author">${escapeHtml(commit.author || '')}</span>
                <span class="curator-commit-time">${relTime(commit.date)}</span>
            </div>
            ${commit.body ? `<div class="curator-commit-body">${escapeHtml(commit.body)}</div>` : ''}
        </div>
    `).join('')}</div>`;
}

// Render the Conversation tab: all comments across the review.
function renderConversationTab(review, allComments) {
    if (!allComments || !allComments.length) {
        return `<div class="curator-empty">No comments yet.</div>`;
    }
    // Group comments by file:line
    const grouped = {};
    allComments.forEach(comment => {
        const key = comment.line_key || 'general';
        if (!grouped[key]) grouped[key] = [];
        grouped[key].push(comment);
    });
    let html = `<div class="curator-conversation-list">`;
    Object.entries(grouped).forEach(([key, comments]) => {
        const isGeneral = key === 'general';
        html += `<div class="curator-conversation-thread">
            <div class="curator-conversation-thread-header">
                ${isGeneral ? '<span class="curator-muted">General discussion</span>' : `<code class="curator-conversation-location">${escapeHtml(key)}</code>`}
            </div>
            ${comments.map(c => renderComment(c)).join('')}
        </div>`;
    });
    html += `</div>`;
    // Add a general comment form at the bottom
    html += `<form class="curator-general-comment-form">
        <div class="curator-detail-label">Add a general comment</div>
        <textarea class="curator-comment-input" placeholder="Add a general comment..." maxlength="2000" aria-label="General comment"></textarea>
        <div class="curator-comment-form-actions">
            <button type="submit" class="btn btn-primary btn-sm">Comment</button>
        </div>
    </form>`;
    return html;
}

// The review page state machine.
let reviewState = {
    jobId: null,
    review: null,
    comments: [],
    activeTab: 'changes',
    loading: false,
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
        throw new Error(typeof msg === 'string' ? msg : JSON.stringify(msg));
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
        throw new Error(typeof msg === 'string' ? msg : JSON.stringify(msg));
    }
    return data;
}

async function deleteJson(path) {
    const res = await fetch(`/api/curator/${path}`, { method: 'DELETE' });
    let data = {};
    try { data = await res.json(); } catch (_e) { data = {}; }
    if (!res.ok) {
        const msg = data.error || data.detail || `HTTP ${res.status}`;
        throw new Error(typeof msg === 'string' ? msg : JSON.stringify(msg));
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

function renderTabs() {
    const tabs = document.getElementById('curator-review-tabs');
    if (!tabs) return;
    const tabItems = [
        { id: 'changes', label: 'Changes', count: null },
        { id: 'commits', label: 'Commits', count: reviewState.review?.commits?.length || 0 },
        { id: 'conversation', label: 'Conversation', count: reviewState.comments?.length || 0 },
    ];
    tabs.innerHTML = tabItems.map(t => `
        <button type="button" class="curator-subtab ${t.id === reviewState.activeTab ? 'active' : ''}" data-tab="${t.id}">
            ${escapeHtml(t.label)}${t.count != null ? ` <span class="curator-subtab-count">${t.count}</span>` : ''}
        </button>
    `).join('');
}

function renderTabContent() {
    const container = document.getElementById('curator-review-tab-content');
    if (!container) return;
    // Build comments by line for the diff view
    const commentsByLine = {};
    (reviewState.comments || []).forEach(c => {
        if (c.line_key) {
            if (!commentsByLine[c.line_key]) commentsByLine[c.line_key] = [];
            commentsByLine[c.line_key].push(c);
        }
    });
    let html = '';
    if (reviewState.activeTab === 'changes') {
        html = renderChangesTab(reviewState.review, commentsByLine);
    } else if (reviewState.activeTab === 'commits') {
        html = renderCommitsTab(reviewState.review);
    } else if (reviewState.activeTab === 'conversation') {
        html = renderConversationTab(reviewState.review, reviewState.comments);
    }
    container.innerHTML = html;
    // Attach event listeners for comment toggles
    attachCommentListeners();
}

function attachCommentListeners() {
    // Comment toggle buttons
    document.querySelectorAll('.curator-comment-toggle').forEach(btn => {
        btn.onclick = (e) => {
            e.stopPropagation();
            const lineKey = btn.dataset.lineKey;
            const thread = document.querySelector(`.curator-comment-thread[data-line-key="${escapeHtml(lineKey)}"]`);
            if (thread) {
                thread.classList.toggle('d-none');
            }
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
            setStatus('Posting comment...');
            try {
                await postJson(`jobs/${encodeURIComponent(reviewState.jobId)}/comments`, { body, line_key: lineKey });
                textarea.value = '';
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
                await postJson(`jobs/${encodeURIComponent(reviewState.jobId)}/comments`, { body, line_key: 'general' });
                textarea.value = '';
                await loadReview();
                setStatus('Comment posted');
            } catch (err) {
                setStatus('Failed to post comment: ' + err.message, true);
            }
        };
    }
}

function renderVerdictBar() {
    const bar = document.getElementById('curator-review-verdict-bar');
    if (!bar) return;
    const isAwaiting = reviewState.review && reviewState.review.state === 'awaiting_review';
    const hasDecision = reviewState.review && reviewState.review.decision && reviewState.review.decision !== 'awaiting_review';
    if (!isAwaiting && !hasDecision) {
        bar.innerHTML = '';
        return;
    }
    const buttons = isAwaiting
        ? `
            <button type="button" class="btn btn-primary" data-verdict="approve">Approve</button>
            <button type="button" class="btn btn-secondary" data-verdict="change_myself">Change code myself</button>
            <button type="button" class="btn btn-secondary" data-verdict="send_back">Send back to AI</button>
            <button type="button" class="btn btn-danger" data-verdict="disapprove">Disapprove</button>
        `
        : `<span class="curator-review-verdict-label">Decision: <span class="curator-pill ${reviewDecisionClass(reviewState.review.decision)}">${escapeHtml(reviewDecisionLabel(reviewState.review.decision))}</span></span>`;
    bar.innerHTML = `<div class="curator-review-verdict-actions">${buttons}</div>`;
    // Attach verdict button listeners
    bar.querySelectorAll('[data-verdict]').forEach(btn => {
        btn.onclick = async () => {
            const verdict = btn.dataset.verdict;
            setStatus(`Submitting ${verdict}...`);
            showLoading(true);
            try {
                await postJson(`jobs/${encodeURIComponent(reviewState.jobId)}/verdict`, { verdict });
                setStatus('Verdict submitted');
                await loadReview();
            } catch (err) {
                setStatus('Failed to submit verdict: ' + err.message, true);
            } finally {
                showLoading(false);
            }
        };
    });
}

async function loadReview() {
    if (!reviewState.jobId) return;
    showLoading(true);
    setStatus('Loading review...');
    try {
        const [reviewRes, commentsRes] = await Promise.all([
            getJson(`jobs/${encodeURIComponent(reviewState.jobId)}/review`),
            getJson(`jobs/${encodeURIComponent(reviewState.jobId)}/comments`),
        ]);
        reviewState.review = reviewRes.review || reviewRes;
        reviewState.comments = commentsRes.comments || [];
        renderTabs();
        renderTabContent();
        renderVerdictBar();
        setStatus('');
    } catch (err) {
        setStatus('Failed to load review: ' + err.message, true);
    } finally {
        showLoading(false);
    }
}

function switchTab(tabId) {
    reviewState.activeTab = tabId;
    renderTabs();
    renderTabContent();
}

// Initialize the review page for a given job ID.
function initReviewPage(jobId) {
    reviewState.jobId = jobId;
    reviewState.activeTab = 'changes';
    reviewState.review = null;
    reviewState.comments = [];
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
        backBtn.onclick = () => {
            // Navigate back to curator view
            const curatorTab = document.querySelector('[data-tab="curator"]');
            if (curatorTab) curatorTab.click();
        };
    }
}

// Build the "Needs your review" list item for the curator header/badge.
function buildReviewQueueItem(job) {
    const id = escapeHtml(job.id);
    const title = escapeHtml((job.title || '').trim() || job.id);
    const model = escapeHtml(job.model || '');
    const age = job.updated_at ? relTime(job.updated_at) : '';
    return `<button type="button" class="curator-review-queue-item" data-review-job="${id}" title="${escapeHtml(model)}">
        <span class="curator-review-queue-title">${title}</span>
        <span class="curator-review-queue-meta">${age}</span>
    </button>`;
}

function renderReviewQueue(jobs) {
    const container = document.getElementById('curator-review-queue');
    if (!container) return;
    const awaiting = jobs.filter(j => j.state === 'awaiting_review');
    if (!awaiting.length) {
        container.innerHTML = '';
        container.classList.add('d-none');
        return;
    }
    container.classList.remove('d-none');
    container.innerHTML = `<div class="curator-review-queue-header">Needs your review (${awaiting.length})</div>
        <div class="curator-review-queue-list">${awaiting.map(buildReviewQueueItem).join('')}</div>`;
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
    initReviewPage(jobId);
}

// Show the curator main view, hide the review page.
function showCuratorView() {
    const curatorView = document.getElementById('view-curator');
    const reviewView = document.getElementById('view-curator-review');
    if (reviewView) reviewView.classList.add('d-none');
    if (curatorView) curatorView.classList.remove('d-none');
    reviewState.jobId = null;
    reviewState.review = null;
    reviewState.comments = [];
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
        parseDiff,
        renderFileDiff,
        renderComment,
        renderChangesTab,
        renderCommitsTab,
        renderConversationTab,
        buildReviewQueueItem,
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