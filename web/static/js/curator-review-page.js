// Curator Review Page module - main page logic and state management
(function () {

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
    verdictIdempotencyKeys: {},
    editorIdempotencyKey: null,
};

async function loadReview() {
    if (!reviewState.jobId) return;
    showLoading(true);
    setStatus('Loading review...');
    try {
        const [reviewRes, commentsRes] = await Promise.all([
            window.curatorReviewAPI.getJson(`jobs/${encodeURIComponent(reviewState.jobId)}/diff`),
            window.curatorReviewAPI.getJson(`jobs/${encodeURIComponent(reviewState.jobId)}/comments`),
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
        renderContextCards(reviewRes);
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
    }
}

// Render context cards: why needed, AI summary, change size
function renderContextCards(review) {
    const container = document.getElementById('curator-review-context');
    if (!container) return;
    
    const cards = [];
    
    // Why needed
    if (review.why) {
        cards.push({
            label: 'Why Human Review Needed',
            value: review.why
        });
    }
    
    // AI reviewer summary
    if (review.ai_review_summary) {
        cards.push({
            label: 'AI Reviewer Summary',
            value: review.ai_review_summary
        });
    } else if (review.ai_issues && review.ai_issues.length > 0) {
        cards.push({
            label: 'AI Issues Found',
            value: review.ai_issues.map(i => `[${i.severity}] ${i.file}: ${i.detail}`).join('\n')
        });
    }
    
    // Change size
    if (review.additions !== undefined || review.deletions !== undefined) {
        cards.push({
            label: 'Change Size',
            value: `+${review.additions || 0} lines added, -${review.deletions || 0} lines removed across ${review.files?.length || 0} files`
        });
    }
    
    if (cards.length === 0) {
        container.classList.add('d-none');
        return;
    }
    
    container.classList.remove('d-none');
    container.replaceChildren(...cards.map(card => {
        const cardEl = document.createElement('div');
        cardEl.className = 'curator-review-context-card';
        const label = document.createElement('div');
        label.className = 'curator-review-context-label';
        label.textContent = card.label;
        const value = document.createElement('div');
        value.className = 'curator-review-context-value';
        value.textContent = card.value;
        cardEl.append(label, value);
        return cardEl;
    }));
}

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
        const btn = window.curatorReviewDiff.createElement('button', `curator-subtab ${t.id === reviewState.activeTab ? 'active' : ''}`, '', {
            dataset: { tab: t.id },
            attributes: { type: 'button' }
        });
        const label = window.curatorReviewDiff.createText(t.label);
        btn.appendChild(label);
        if (t.count != null) {
            const count = window.curatorReviewDiff.createElement('span', 'curator-subtab-count', String(t.count));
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
        content = window.curatorReviewDiff.renderChangesTab(reviewState.review, reviewState.comments, reviewState.headSha, reviewState.viewedFiles, reviewState);
    } else if (reviewState.activeTab === 'commits') {
        content = window.curatorReviewDiff.renderCommitsTab(reviewState.review);
    } else if (reviewState.activeTab === 'conversation') {
        content = window.curatorReviewDiff.renderConversationTab(reviewState.comments);
    }
    if (content) container.appendChild(content);
    attachListeners();
}

function switchTab(tabId) {
    reviewState.activeTab = tabId;
    renderTabs();
    renderTabContent();
}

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
    window.curatorReviewComments.attachCommentListeners(reviewState);

    // View toggle for files
    document.querySelectorAll('.curator-view-toggle').forEach(btn => {
        btn.onclick = () => {
            const file = btn.dataset.file;
            const key = `viewed:${reviewState.headSha}:${file}`;
            if (reviewState.viewedFiles.has(key)) {
                reviewState.viewedFiles.delete(key);
                btn.classList.remove('viewed');
                btn.textContent = btn.classList.contains('curator-file-list-item') ? 'View' : 'Mark viewed';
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
            
            // On mobile, also scroll to the file in the diff view
            if (window.innerWidth < 640) {
                const target = document.querySelector(`.curator-diff-file[data-file="${CSS.escape(file)}"]`);
                if (target) target.scrollIntoView({ behavior: 'smooth', block: 'start' });
            }
        };
    });

    // File list item click -> show that file in diff view
    document.querySelectorAll('.curator-file-list-item').forEach(item => {
        item.onclick = () => {
            const file = item.dataset.file;
            const target = document.querySelector(`.curator-diff-file[data-file="${CSS.escape(file)}"]`);
            if (target) target.scrollIntoView({ behavior: 'smooth', block: 'start' });
            // Update active state
            document.querySelectorAll('.curator-file-list-item').forEach(i => i.classList.remove('active'));
            item.classList.add('active');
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
    const actions = window.curatorReviewDiff.createElement('div', 'curator-review-verdict-actions');
    
    const isAwaiting = reviewState.review && (reviewState.review.state === 'awaiting_review' || reviewState.review.state === 'needs_human');
    const hasDecision = reviewState.review && reviewState.review.decision && reviewState.review.decision !== 'awaiting_review';
    
    if (!isAwaiting && !hasDecision) {
        return;
    }

    if (isAwaiting) {
        // Approve button
        const approveBtn = window.curatorReviewDiff.createElement('button', 'btn btn-primary', 'Approve', {
            dataset: { verdict: 'approve' },
            attributes: { type: 'button' }
        });
        approveBtn.style.minWidth = '140px';
        approveBtn.style.minHeight = '44px';
        approveBtn.title = 'Record approval - does not merge or deploy';
        
        // Change code myself button
        const changeBtn = window.curatorReviewDiff.createElement('button', 'btn btn-secondary', 'Change code myself', {
            dataset: { verdict: 'change_myself' },
            attributes: { type: 'button' }
        });
        changeBtn.style.minWidth = '140px';
        changeBtn.style.minHeight = '44px';
        changeBtn.title = 'Open editor to make changes directly';
        
        // Send back to AI button
        const sendBackBtn = window.curatorReviewDiff.createElement('button', 'btn btn-secondary', 'Send back with suggestions', {
            dataset: { verdict: 'send_back' },
            attributes: { type: 'button' }
        });
        sendBackBtn.style.minWidth = '140px';
        sendBackBtn.style.minHeight = '44px';
        sendBackBtn.title = 'Send back to AI with fix suggestions from open comments';
        
        // Disapprove button
        const disapproveBtn = window.curatorReviewDiff.createElement('button', 'btn btn-danger', 'Disapprove', {
            dataset: { verdict: 'disapprove' },
            attributes: { type: 'button' }
        });
        disapproveBtn.style.minWidth = '140px';
        disapproveBtn.style.minHeight = '44px';
        disapproveBtn.title = 'Reject this change - a reason is required';
        
        // Save comments link
        const saveLink = window.curatorReviewDiff.createElement('a', 'curator-save-comments-link', 'Save comments', {
            attributes: { href: '#', style: 'margin-left:auto; display:flex; align-items:center; color:#38bdf8;' }
        });

        actions.append(approveBtn, changeBtn, sendBackBtn, disapproveBtn, saveLink);

        // Attach verdict handlers
        actions.querySelectorAll('[data-verdict]').forEach(btn => {
            btn.onclick = async () => {
                const verdict = btn.dataset.verdict;
                if (verdict === 'change_myself') {
                    window.curatorReviewEditor.openEditor(reviewState);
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
        const label = window.curatorReviewDiff.createElement('span', 'curator-review-verdict-label');
        const decisionText = window.curatorReviewDiff.createText('Decision: ');
        const pill = window.curatorReviewDiff.createElement('span', `curator-pill ${reviewDecisionClass(reviewState.review.decision)}`, reviewDecisionLabel(reviewState.review.decision));
        label.append(decisionText, pill);
        actions.appendChild(label);
    }
    bar.appendChild(actions);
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
        await window.curatorReviewAPI.postJson(`jobs/${encodeURIComponent(reviewState.jobId)}/verdict`, {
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
        const panel = window.curatorReviewDiff.createElement('div', 'curator-verdict-panel d-none');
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
        
        const titleEl = window.curatorReviewDiff.createElement('h3', null, title, { id: 'curator-verdict-title' });
        const msgEl = window.curatorReviewDiff.createElement('p', 'curator-muted', message);
        
        const inputWrapper = window.curatorReviewDiff.createElement('div', 'curator-verdict-input-wrapper');
        let textarea;
        if (showInput) {
            const label = window.curatorReviewDiff.createElement('label', 'curator-verdict-input-label', inputLabel);
            textarea = window.curatorReviewDiff.createElement('textarea', 'curator-verdict-input', '', {
                attributes: { placeholder: inputPlaceholder, maxlength: '2000', 'aria-label': inputLabel, rows: '3', required: inputRequired }
            });
            textarea.style.minHeight = '80px';
            textarea.style.width = '100%';
            textarea.style.boxSizing = 'border-box';
            inputWrapper.append(label, textarea);
        }
        
        const actions = window.curatorReviewDiff.createElement('div', 'curator-verdict-actions');
        const confirmBtn = window.curatorReviewDiff.createElement('button', 'btn btn-primary', 'Confirm', {
            attributes: { type: 'button' }
        });
        confirmBtn.style.minWidth = '100px';
        confirmBtn.style.minHeight = '44px';
        
        const cancelBtn = window.curatorReviewDiff.createElement('button', 'btn btn-secondary', 'Go back', {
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

function relTime(iso) {
    const then = new Date(iso).getTime();
    if (!iso || Number.isNaN(then)) return '';
    const secs = Math.max(0, Math.round((Date.now() - then) / 1000));
    if (secs < 60) return `${secs}s ago`;
    if (secs < 3600) return `${Math.round(secs / 60)}m ago`;
    if (secs < 86400) return `${Math.round(secs / 3600)}h ago`;
    return `${Math.round(secs / 86400)}d ago`;
}

function showLoading(show) {
    const overlay = document.getElementById('curator-review-loading');
    if (overlay) overlay.classList.toggle('d-none', !show);
    reviewState.loading = show;
}

function setStatus(text, isError = false) {
    const el = document.getElementById('curator-review-status');
    if (el) {
        el.textContent = text;
        el.className = isError ? 'curator-review-status curator-error' : 'curator-review-status';
        if (text) el.classList.remove('d-none');
        else el.classList.add('d-none');
    }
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

// Build the "Needs your review" list item for the curator header/badge.
function buildReviewQueueItem(review) {
    const id = window.curatorReviewDiff.escapeHtml(review.job_id);
    const title = window.curatorReviewDiff.escapeHtml((review.title || '').trim() || review.job_id);
    const why = window.curatorReviewDiff.escapeHtml(review.why || '');
    const question = window.curatorReviewDiff.escapeHtml(review.question || '');
    const size = `+${review.additions || 0} -${review.deletions || 0}`;
    const age = review.updated_at ? relTime(review.updated_at) : '';
    return `<button type="button" class="curator-review-queue-item" data-review-job="${id}" title="${why}">
        <div class="curator-review-queue-title">${title}</div>
        <div class="curator-review-queue-why">${why}</div>
        <div class="curator-review-queue-question">${question}</div>
        <div class="curator-review-queue-meta">${size} • ${age}</div>
    </button>`;
}

// Create a review queue item as a DOM element
function createReviewQueueItemElement(review) {
    const id = window.curatorReviewDiff.escapeHtml(review.job_id);
    const title = window.curatorReviewDiff.escapeHtml((review.title || '').trim() || review.job_id);
    const why = window.curatorReviewDiff.escapeHtml(review.why || '');
    const question = window.curatorReviewDiff.escapeHtml(review.question || '');
    const size = `+${review.additions || 0} -${review.deletions || 0}`;
    const age = review.updated_at ? relTime(review.updated_at) : '';
    
    const btn = window.curatorReviewDiff.createElement('button', 'curator-review-queue-item', null, {
        dataset: { reviewJob: id },
        attributes: { type: 'button', title: why }
    });
    
    const titleDiv = window.curatorReviewDiff.createElement('div', 'curator-review-queue-title', title);
    const whyDiv = window.curatorReviewDiff.createElement('div', 'curator-review-queue-why', why);
    const questionDiv = window.curatorReviewDiff.createElement('div', 'curator-review-queue-question', question);
    const metaDiv = window.curatorReviewDiff.createElement('div', 'curator-review-queue-meta', `${size} • ${age}`);
    
    btn.append(titleDiv, whyDiv, questionDiv, metaDiv);
    return btn;
}

function renderReviewQueue(reviews) {
    const container = document.getElementById('curator-review-queue');
    if (!container) return;
    const waiting = reviews.filter(r => r.state === 'waiting' || r.state === 'needs_human');
    if (!waiting.length) {
        container.replaceChildren();
        container.classList.add('d-none');
        // Show empty state
        const empty = window.curatorReviewDiff.createElement('div', 'curator-review-queue-empty', 'Nothing needs you');
        container.appendChild(empty);
        return;
    }
    container.classList.remove('d-none');
    
    // Build using DOM elements
    const header = window.curatorReviewDiff.createElement('div', 'curator-review-queue-header', `Needs your review (${waiting.length})`);
    const list = window.curatorReviewDiff.createElement('div', 'curator-review-queue-list');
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
    
    // Keyboard shortcuts
    document.addEventListener('keydown', (e) => {
        // Don't trigger shortcuts when typing in inputs
        if (e.target.tagName === 'INPUT' || e.target.tagName === 'TEXTAREA' || e.target.isContentEditable) return;
        
        if (!reviewState.jobId) return;
        
        switch (e.key) {
            case 'j':
                e.preventDefault();
                navigateFile(1);
                break;
            case 'k':
                e.preventDefault();
                navigateFile(-1);
                break;
            case 'c':
                e.preventDefault();
                focusFirstComment();
                break;
            case '?':
                e.preventDefault();
                showKeyboardHelp();
                break;
        }
    });
}

function navigateFile(direction) {
    const files = reviewState.review?.files;
    if (!files || !files.length) return;
    
    const fileListItems = document.querySelectorAll('.curator-file-list-item');
    let currentIndex = -1;
    fileListItems.forEach((item, i) => {
        if (item.classList.contains('active')) currentIndex = i;
    });
    
    let newIndex = currentIndex + direction;
    if (newIndex < 0) newIndex = files.length - 1;
    if (newIndex >= files.length) newIndex = 0;
    
    const newItem = fileListItems[newIndex];
    if (newItem) {
        newItem.click();
        newItem.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
    }
}

function focusFirstComment() {
    const firstToggle = document.querySelector('.curator-comment-toggle');
    if (firstToggle) {
        firstToggle.focus();
        firstToggle.click();
    }
}

function showKeyboardHelp() {
    const help = `
Keyboard Shortcuts:
• j / k - Next / Previous file
• c - Focus first comment
• ? - Show this help
• Tab - Navigate UI elements
• Escape - Close dialogs/panels
    `.trim();
    alert(help);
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
    // Keyboard navigation shortcuts
    setupKeyboardNav();
}

function setupKeyboardNav() {
    let focusedFileIndex = 0;
    const fileElements = document.querySelectorAll('.curator-diff-file, .curator-file-list-item');
    
    function navigateFiles(direction) {
        if (fileElements.length === 0) return;
        // Remove focus from current
        if (focusedFileIndex >= 0 && fileElements[focusedFileIndex]) {
            fileElements[focusedFileIndex].classList.remove('keyboard-focused');
        }
        // Calculate new index
        focusedFileIndex = (focusedFileIndex + direction + fileElements.length) % fileElements.length;
        // Focus new element
        const target = fileElements[focusedFileIndex];
        target.classList.add('keyboard-focused');
        target.focus();
    }
    
    function toggleComments() {
        const activeFile = document.querySelector(`.curator-diff-file.keyboard-focused, .curator-file-list-item.keyboard-focused`);
        if (!activeFile) return;
        const filePath = activeFile.dataset.file || activeFile.querySelector('code')?.textContent;
        if (!filePath) return;
        const lineKey = `${filePath}:0`;
        const thread = document.querySelector(`.curator-comment-thread[data-line-key="${CSS.escape(lineKey)}"]`);
        if (thread) {
            thread.classList.toggle('d-none');
        }
    }
    
    document.addEventListener('keydown', (e) => {
        // Respect prefers-reduced-motion
        if (e.key === 'j' && !e.repeat) {
            e.preventDefault();
            navigateFiles(1);
        }
        if (e.key === 'k' && !e.repeat) {
            e.preventDefault();
            navigateFiles(-1);
        }
        if (e.key === 'c' && !e.repeat) {
            e.preventDefault();
            toggleComments();
        }
        if (e.key === '?' && !e.repeat) {
            e.preventDefault();
            // Focus file list search
            const searchInput = document.querySelector('.curator-file-search');
            if (searchInput) searchInput.focus();
        }
    });
    
    // Add focus-visible styles for keyboard navigation
    const style = document.createElement('style');
    style.textContent = `
        .curator-diff-file.keyboard-focused,
        .curator-file-list-item.keyboard-focused {
            outline: 2px solid var(--color-primary);
            outline-offset: 2px;
        }
        .curator-diff-file.keyboard-focused *,
        .curator-file-list-item.keyboard-focused * {
            outline: none !important;
        }
    `;
    document.head.appendChild(style);
}

// Export for global use
window.curatorReviewPage = {
    initReviewPage,
    showReviewPage,
    showCuratorView,
    renderReviewQueue,
    loadReview,
    reviewState,
};

})();