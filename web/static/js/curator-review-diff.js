// Curator Review Diff View module - handles diff rendering and interactions
(function () {

function escapeHtml(value) {
    return String(value == null ? '' : value)
        .replace(/&/g, '&amp;')
        .replace(/</g, '&lt;')
        .replace(/>/g, '&gt;')
        .replace(/"/g, '&quot;')
        .replace(/'/g, '&#39;');
}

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

// Compute intra-line diff for changed words
function computeInlineDiff(oldText, newText) {
    // Simple word-level diff
    const oldWords = oldText.split(/(\s+)/);
    const newWords = newText.split(/(\s+)/);
    
    const m = oldWords.length;
    const n = newWords.length;
    const dp = Array(m + 1).fill(null).map(() => Array(n + 1).fill(0));
    
    for (let i = 1; i <= m; i++) {
        for (let j = 1; j <= n; j++) {
            if (oldWords[i - 1] === newWords[j - 1]) {
                dp[i][j] = dp[i - 1][j - 1] + 1;
            } else {
                dp[i][j] = Math.max(dp[i - 1][j], dp[i][j - 1]);
            }
        }
    }
    
    const result = [];
    let i = m, j = n;
    
    while (i > 0 || j > 0) {
        if (i > 0 && j > 0 && oldWords[i - 1] === newWords[j - 1]) {
            result.unshift({ type: 'context', text: oldWords[i - 1] });
            i--; j--;
        } else if (j > 0 && (i === 0 || dp[i][j - 1] >= dp[i - 1][j])) {
            result.unshift({ type: 'add', text: newWords[j - 1] });
            j--;
        } else if (i > 0) {
            result.unshift({ type: 'del', text: oldWords[i - 1] });
            i--;
        }
    }
    
    return result;
}

function renderInlineDiff(inlineDiff) {
    const container = createElement('span');
    inlineDiff.forEach(part => {
        if (part.type === 'context') {
            container.appendChild(createText(part.text));
        } else if (part.type === 'add') {
            const span = createElement('span', 'curator-inline-add', part.text);
            container.appendChild(span);
        } else if (part.type === 'del') {
            const span = createElement('span', 'curator-inline-del', part.text);
            container.appendChild(span);
        }
    });
    return container;
}

// Parse the structured diff JSON from the API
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

// Render a comment using DOM elements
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

function relTime(iso) {
    const then = new Date(iso).getTime();
    if (!iso || Number.isNaN(then)) return '';
    const secs = Math.max(0, Math.round((Date.now() - then) / 1000));
    if (secs < 60) return `${secs}s ago`;
    if (secs < 3600) return `${Math.round(secs / 60)}m ago`;
    if (secs < 86400) return `${Math.round(secs / 3600)}h ago`;
    return `${Math.round(secs / 86400)}d ago`;
}

// Render a file diff using DOM elements
function createFileDiffElement(file, commentsByLocation, headSha, viewedFiles, reviewState) {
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

    header.append(statusBadge, pathSpan, statsSpan, viewBtn);

    // Fold generated/large/binary files
    if (file.binary) {
        const notice = createElement('div', 'curator-diff-notice curator-muted', 'Binary file - no diff available');
        wrapper.append(header, notice);
        return wrapper;
    }
    if (file.tooLarge) {
        const notice = createElement('div', 'curator-diff-notice curator-muted', 'File too large to display fully');
        wrapper.append(header, notice);
    }
    if (file.generated) {
        const notice = createElement('div', 'curator-diff-notice curator-muted', 'Generated file');
        header.appendChild(notice);
    }

    const hunksContainer = createElement('div', 'curator-diff-hunks');
    file.hunks.forEach((hunk, hunkIndex) => {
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
            
            // For modified lines (add+del pairs), show inline diff
            // This is a simplified version - in reality we'd need to match add/del pairs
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
                saveDrafts(reviewState);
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
function renderChangesTab(review, comments, headSha, viewedFiles, reviewState) {
    const container = createElement('div', 'curator-changes-tab');
    
    if (!review || !review.files || !review.files.length) {
        container.appendChild(createElement('div', 'curator-empty', 'No changes in this review.'));
        return container;
    }

    // Create the layout: file list on left, diff on right
    const layout = createElement('div', 'curator-changes-layout');
    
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
        diffView.appendChild(createFileDiffElement(file, commentsByLocation, headSha, viewedFiles, reviewState));
    });

    layout.append(fileList, diffView);
    container.appendChild(layout);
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
        saveDrafts(reviewState);
    });
    
    const actions = createElement('div', 'curator-comment-form-actions');
    const submitBtn = createElement('button', 'btn btn-primary btn-sm', 'Comment', { attributes: { type: 'submit' } });
    actions.appendChild(submitBtn);
    form.append(label, textarea, actions);
    container.appendChild(form);

    return container;
}

// Load draft comments from localStorage
function loadDrafts(reviewState) {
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

function saveDrafts(reviewState) {
    try {
        const obj = Object.fromEntries(reviewState.draftComments);
        localStorage.setItem(`curator-drafts-${reviewState.jobId}`, JSON.stringify(obj));
    } catch (_e) {}
}

function loadViewedFiles(reviewState) {
    try {
        const stored = localStorage.getItem(`curator-viewed-${reviewState.headSha}`);
        if (stored) {
            reviewState.viewedFiles = new Set(JSON.parse(stored));
        }
    } catch (_e) {
        reviewState.viewedFiles = new Set();
    }
}

function saveViewedFiles(reviewState) {
    if (!reviewState.headSha) return;
    try {
        localStorage.setItem(`curator-viewed-${reviewState.headSha}`, JSON.stringify([...reviewState.viewedFiles]));
    } catch (_e) {}
}

// Export for global use
window.curatorReviewDiff = {
    escapeHtml,
    createElement,
    createText,
    parseStructuredDiff,
    createCommentElement,
    renderChangesTab,
    renderCommitsTab,
    renderConversationTab,
    loadDrafts,
    saveDrafts,
    loadViewedFiles,
    saveViewedFiles,
    computeInlineDiff,
    renderInlineDiff,
};

})();