// Curator Review API module - HTTP helpers
(function () {
    'use strict';

    async function getJson(path) {
        const res = await fetch(`/api/curator/${path}`, {
            headers: { 'Accept': 'application/json' }
        });
        let body = {};
        try { body = await res.json(); } catch (_e) { body = {}; }
        if (!res.ok) {
            const msg = body.error || body.detail || `HTTP ${res.status}`;
            const err = new Error(typeof msg === 'string' ? msg : JSON.stringify(msg));
            err.status = res.status;
            err.data = body;
            throw err;
        }
        return body;
    }

    async function postJson(path, body) {
        const res = await fetch(`/api/curator/${path}`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json', 'Accept': 'application/json' },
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
            headers: { 'Content-Type': 'application/json', 'Accept': 'application/json' },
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

    // Expose globally
    window.curatorReviewAPI = {
        getJson,
        postJson,
        patchJson,
    };
})();