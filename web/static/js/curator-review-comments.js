// Curator Review Comments module - handles comment interactions
(function () {

function attachCommentListeners(reviewState) {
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
                await window.curatorReviewAPI.postJson(`jobs/${encodeURIComponent(reviewState.jobId)}/comments`, {
                    path,
                    side: 'new',
                    line,
                    start_line: line,
                    body,
                    head_sha: reviewState.headSha,
                });
                textarea.value = '';
                reviewState.draftComments.delete(lineKey);
                saveDrafts(reviewState);
                await window.curatorReviewPage.loadReview();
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
                await window.curatorReviewAPI.postJson(`jobs/${encodeURIComponent(reviewState.jobId)}/comments`, {
                    body,
                    head_sha: reviewState.headSha,
                });
                textarea.value = '';
                reviewState.draftComments.delete('general');
                saveDrafts(reviewState);
                await window.curatorReviewPage.loadReview();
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
                await window.curatorReviewAPI.patchJson(`comments/${encodeURIComponent(commentId)}`, { resolved: true });
                await window.curatorReviewPage.loadReview();
                setStatus('Comment resolved');
            } catch (err) {
                setStatus('Failed to resolve: ' + err.message, true);
            }
        };
    });
}

function setStatus(text, isError = false) {
    const el = document.getElementById('curator-review-status');
    if (el) {
        el.textContent = text;
        el.className = isError ? 'curator-review-status curator-error' : 'curator-review-status';
        el.classList.remove('d-none');
    }
}

function saveDrafts(reviewState) {
    try {
        const obj = Object.fromEntries(reviewState.draftComments);
        localStorage.setItem(`curator-drafts-${reviewState.jobId}`, JSON.stringify(obj));
    } catch (_e) {}
}

// Export for global use
window.curatorReviewComments = {
    attachCommentListeners,
    setStatus,
    saveDrafts,
};

})();