// Curator Review Editor module - handles the file editor modal
(function () {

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
    const container = document.createElement('div');
    diffLines.forEach(line => {
        const lineEl = document.createElement('div');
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

function openEditor(reviewState) {
    const editorModal = document.getElementById('curator-editor-modal');
    if (!editorModal) return;
    // A closed dialog is display:none by default; showModal sets [open] so the
    // editor really covers the page. d-none removal keeps the CSS contract.
    editorModal.classList.remove('d-none');
    if (!editorModal.open) editorModal.showModal();
    // Initialize editor state
    reviewState.editorFiles = [];
    reviewState.editorCurrentFile = null;
    reviewState.editorOriginalContent = '';
    // Load files for editing
    loadEditorFiles(reviewState);
    // Attach editor event listeners (only once)
    if (!window._curatorEditorListenersAttached) {
        attachEditorListeners(reviewState);
        window._curatorEditorListenersAttached = true;
    }
}

async function loadEditorFiles(reviewState) {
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
    renderEditorFileList(reviewState);
    
    // Select first file by default (will trigger lazy load)
    if (reviewState.editorFiles.length > 0) {
        selectEditorFile(0, reviewState);
    }
}

function createElement(tag, className, textContent, attributes) {
    const el = document.createElement(tag);
    if (className) el.className = className;
    if (textContent !== undefined && textContent !== null) el.textContent = textContent;
    if (attributes) {
        Object.entries(attributes).forEach(([key, value]) => {
            if (key === 'dataset') {
                Object.entries(value).forEach(([dk, dv]) => el.dataset[dk] = dv);
            } else if (key === 'attributes') {
                Object.entries(value).forEach(([ak, av]) => { el.setAttribute(ak, av); });
            } else {
                el.setAttribute(key, value);
            }
        });
    }
    return el;
}

async function loadEditorFileContent(index, reviewState) {
    const file = reviewState.editorFiles[index];
    if (file.loaded || file.error) return; // Already loaded or failed
    
    try {
        const params = new URLSearchParams();
        params.append('path', file.path);
        if (reviewState.headSha) params.append('ref', reviewState.headSha);
        const res = await window.curatorReviewAPI.getJson(`jobs/${encodeURIComponent(reviewState.jobId)}/file?${params.toString()}`);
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
                updateDiffPreview(reviewState);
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
            updateDiffPreview(reviewState);
        }
    }
    
    // Update file list item to show error state if needed
    renderEditorFileList(reviewState);
}

function renderEditorFileList(reviewState) {
    const container = document.getElementById('curator-editor-files');
    if (!container) return;
    container.replaceChildren();
    
    reviewState.editorFiles.forEach((file, index) => {
        const item = createElement('button', `curator-editor-file-item ${index === reviewState.editorCurrentFile ? 'active' : ''} ${file.error ? 'curator-error' : ''} ${file.dirty ? 'curator-dirty' : ''}`, '', {
            dataset: { index: String(index) },
            attributes: { type: 'button' }
        });
        item.style.marginBottom = '0.25rem';
        const pathSpan = createElement('span', null, file.path);
        item.appendChild(pathSpan);
        item.onclick = () => selectEditorFile(index, reviewState);
        container.appendChild(item);
    });
}

function selectEditorFile(index, reviewState) {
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
    
    // Update file list active state
    document.querySelectorAll('.curator-editor-file-item').forEach((item, i) => {
        const fileItem = reviewState.editorFiles[i];
        if (i === index) {
            item.classList.add('active');
            item.classList.remove('curator-error', 'curator-dirty');
            if (fileItem.error) item.classList.add('curator-error');
            else if (fileItem.dirty) item.classList.add('curator-dirty');
        } else {
            item.classList.remove('active');
            item.classList.remove('curator-error', 'curator-dirty');
            if (fileItem.error) item.classList.add('curator-error');
            else if (fileItem.dirty) item.classList.add('curator-dirty');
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
        loadEditorFileContent(index, reviewState);
    }
    
    // Update diff preview
    updateDiffPreview(reviewState);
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

function updateDiffPreview(reviewState) {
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

function attachEditorListeners(reviewState) {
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
            updateDiffPreview(reviewState);
        }
    });
    
    // Update line numbers and diff on input
    textarea.addEventListener('input', () => {
        updateLineNumbers();
        updateDiffPreview(reviewState);
        checkUnsavedChanges();
        // Mark current file as dirty
        if (reviewState.editorCurrentFile !== null && 
            reviewState.editorCurrentFile < reviewState.editorFiles.length) {
            const file = reviewState.editorFiles[reviewState.editorCurrentFile];
            file.dirty = textarea.value !== file.originalContent;
            // Update dirty indicator in file list
            renderEditorFileList(reviewState);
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
    showDiffCheckbox.addEventListener('change', () => updateDiffPreview(reviewState));
    
    // Save button
    saveBtn.onclick = async () => {
        await saveEditorFile(reviewState);
        checkUnsavedChanges();
    };
    
    // Initial check
    checkUnsavedChanges();
}

async function saveEditorFile(reviewState) {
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
    
    // Default message
    const message = 'Manual change from code review';
    
    saveBtn.disabled = true;
    saveBtn.textContent = 'Saving...';
    if (statusEl) statusEl.replaceChildren(createElement('span', 'curator-muted', 'Saving...'));
    
    try {
        const response = await window.curatorReviewAPI.postJson(`jobs/${encodeURIComponent(reviewState.jobId)}/edits`, {
            files: changedFiles,
            message,
            head_sha: reviewState.headSha,
            author: 'You',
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
        await window.curatorReviewPage.loadReview();
        
    } catch (err) {
        // Handle different 409 error types
        if (err.status === 409 && err.data) {
            const errorType = err.data.error;
            
            if (errorType === 'stale') {
                // The code changed meanwhile. Keep the person's text: refresh
                // the head sha and this file's blob sha from the server, then
                // retry the same content once. Only a second conflict opens the
                // side-by-side resolution.
                const userContent = textarea.value;
                const file = reviewState.editorFiles[reviewState.editorCurrentFile];
                const newHeadSha = err.data.head_sha;
                if (newHeadSha) reviewState.headSha = newHeadSha;
                if (statusEl) statusEl.replaceChildren(createElement('span', 'curator-muted',
                    'The code changed meanwhile. Keeping your text and saving on top of the newest version...'));
                let freshBlob = null;
                try {
                    const params = new URLSearchParams();
                    params.append('path', file.path);
                    const res = await window.curatorReviewAPI.getJson(`jobs/${encodeURIComponent(reviewState.jobId)}/file?${params.toString()}`);
                    freshBlob = res.blob_sha || null;
                } catch (_e) { /* fall back to the sha we already hold */ }
                try {
                    const retry = await window.curatorReviewAPI.postJson(`jobs/${encodeURIComponent(reviewState.jobId)}/edits`, {
                        files: [{
                            path: file.path,
                            content: userContent,
                            blob_sha: freshBlob || file.blob_sha || null,
                        }],
                        message: 'Manual change from code review',
                        head_sha: reviewState.headSha,
                        author: 'You',
                        idempotency_key: reviewState.editorIdempotencyKey,
                    });
                    if (retry.head_sha) reviewState.headSha = retry.head_sha;
                    file.content = userContent;
                    file.originalContent = userContent;
                    file.blob_sha = freshBlob || file.blob_sha;
                    file.dirty = false;
                    if (statusEl) statusEl.replaceChildren(createElement('span', 'curator-ok',
                        'Saved. Your text is in, on top of the newest changes.'));
                    saveBtn.textContent = 'Save Changes';
                    saveBtn.disabled = false;
                    delete reviewState.editorIdempotencyKey;
                    await window.curatorReviewPage.loadReview();
                    return;
                } catch (retryErr) {
                    // Still conflicting: show the side-by-side resolution, text intact.
                    textarea.value = userContent;
                    if (retryErr.status === 409 && retryErr.data && retryErr.data.blob_sha) {
                        await handleBlobConflict(retryErr, reviewState, textarea, statusEl, saveBtn);
                        return;
                    }
                    if (statusEl) statusEl.replaceChildren(createElement('span', 'curator-error',
                        'Still conflicting: ' + (retryErr.data && retryErr.data.detail || retryErr.message) + ' Your text is kept in the editor.'));
                    saveBtn.textContent = 'Save Changes';
                    saveBtn.disabled = false;
                    return;
                }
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
                await handleBlobConflict(err, reviewState, textarea, statusEl, saveBtn);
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

async function handleBlobConflict(err, reviewState, textarea, statusEl, saveBtn) {
    // Load the current file at HEAD (omit ref entirely to get current HEAD)
    try {
        const file = reviewState.editorFiles[reviewState.editorCurrentFile];
        const params = new URLSearchParams();
        params.append('path', file.path);
        // Omit ref param entirely to get current HEAD
        const res = await window.curatorReviewAPI.getJson(`jobs/${encodeURIComponent(reviewState.jobId)}/file?${params.toString()}`);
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
                    await window.curatorReviewAPI.postJson(`jobs/${encodeURIComponent(reviewState.jobId)}/edits`, {
                        files: [{
                            path: file.path,
                            content: userContent,
                            blob_sha: serverBlobSha, // Use the NEW blob_sha from server
                        }],
                        message: 'Manual change from code review (forced)',
                        head_sha: headShaForRetry,
                        author: 'You',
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
                    await window.curatorReviewPage.loadReview();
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
                updateDiffPreview(reviewState);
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

// Export for global use
window.curatorReviewEditor = {
    openEditor,
    loadEditorFiles,
    computeDiff,
    renderDiff,
    COMPUTE_DIFF_MAX_LINES,
};

})();