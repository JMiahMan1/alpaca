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

    // crypto.randomUUID and the clipboard only exist over https or on this very machine.
    // The page is opened by its home network address, so both need a way without them.
    function uniqueId() {
        return Array.from(crypto.getRandomValues(new Uint8Array(16)), (b) => b.toString(16).padStart(2, '0')).join('');
    }

    async function copyText(text) {
        if (navigator.clipboard && window.isSecureContext) {
            await navigator.clipboard.writeText(text);
            return;
        }
        const area = document.createElement('textarea');
        area.value = text;
        area.style.position = 'fixed';
        area.style.opacity = '0';
        (document.querySelector('dialog[open]') || document.body).appendChild(area);
        area.select();
        const copied = document.execCommand('copy');
        area.remove();
        if (!copied) throw new Error('copy refused');
    }

    // Expose globally
    window.curatorReviewAPI = {
        getJson,
        postJson,
        patchJson,
        uniqueId,
        copyText,
    };
})();