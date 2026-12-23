// Curator Review API module - handles all API communication
(function () {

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

// Export for global use
window.curatorReviewAPI = {
    getJson,
    postJson,
    patchJson,
    deleteJson,
};

})();