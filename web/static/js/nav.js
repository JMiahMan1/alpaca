// Grouped dashboard navigation: pure helpers + DOM wiring.
// Top-level pure logic is exported for node tests; DOM wiring runs only in a browser.
(function () {
    'use strict';

    const NAV_GROUPS = [
        { id: 'models', label: 'Models', icon: '⚡', tabs: ['monitor', 'requests', 'profiles', 'curator'] },
        { id: 'bench', label: 'Benchmarks', icon: '🎯', tabs: ['general', 'shared', 'tests'] },
        { id: 'studios', label: 'Studios', icon: '🎨', tabs: ['sd', 'audio', 'podcast'] },
        { id: 'help', label: 'Help', icon: '📖', tabs: ['docs', 'whats-new'] }
    ];

    function groupOf(tab) {
        for (let i = 0; i < NAV_GROUPS.length; i++) {
            if (NAV_GROUPS[i].tabs.indexOf(tab) !== -1) return NAV_GROUPS[i].id;
        }
        return null;
    }

    function tabsIn(groupId, available) {
        const g = NAV_GROUPS.find(x => x.id === groupId);
        if (!g) return [];
        const avail = Array.isArray(available) ? available : [];
        return g.tabs.filter(t => avail.indexOf(t) !== -1);
    }

    function lastTabStore(storage) {
        function safeGet(key) {
            try {
                return storage && typeof storage.getItem === 'function' ? storage.getItem(key) : null;
            } catch (e) {
                return null;
            }
        }
        function safeSet(key, val) {
            try {
                if (storage && typeof storage.setItem === 'function') storage.setItem(key, val);
            } catch (e) {
                // swallow storage errors
            }
        }
        return {
            get: function (groupId) {
                const g = NAV_GROUPS.find(x => x.id === groupId);
                const fallback = g && g.tabs.length ? g.tabs[0] : null;
                const v = safeGet('alpaca-nav-last-' + groupId);
                if (v && g && g.tabs.indexOf(v) !== -1) return v;
                return fallback;
            },
            set: function (tab) {
                const gid = groupOf(tab);
                if (gid) safeSet('alpaca-nav-last-' + gid, tab);
                safeSet('alpaca-nav-last', tab);
            },
            lastTab: function () {
                return safeGet('alpaca-nav-last');
            }
        };
    }

    function initialTab(hash, available, store) {
        const avail = Array.isArray(available) ? available : [];
        if (hash && avail.indexOf(hash) !== -1) return hash;
        const last = store && typeof store.lastTab === 'function' ? store.lastTab() : null;
        if (last && avail.indexOf(last) !== -1) return last;
        return 'monitor';
    }

    let store;
    try {
        store = lastTabStore(typeof localStorage !== 'undefined' ? localStorage : null);
    } catch (e) {
        store = lastTabStore(null);
    }

    if (typeof window !== 'undefined') {
        window.alpacaNav = { NAV_GROUPS, groupOf, tabsIn, lastTabStore, initialTab, store };
    }

    if (typeof module !== 'undefined' && module.exports) {
        module.exports = { NAV_GROUPS, groupOf, tabsIn, lastTabStore, initialTab };
    }

    if (typeof document === 'undefined') return;

    function syncGroupUi(tabName) {
        const gid = groupOf(tabName);
        const mainTabs = document.querySelector('.main-tabs');
        if (mainTabs && gid) {
            mainTabs.setAttribute('data-active-group', gid);
        }
        document.querySelectorAll('.nav-group[data-group]').forEach(btn => {
            const isActive = btn.getAttribute('data-group') === gid;
            btn.classList.toggle('active', isActive);
            btn.setAttribute('aria-selected', isActive ? 'true' : 'false');
        });
    }

    document.addEventListener('tabChanged', function (e) {
        const tabName = e && e.detail;
        if (!tabName) return;
        store.set(tabName);
        syncGroupUi(tabName);
    });

    document.addEventListener('DOMContentLoaded', function () {
        const mainTabs = document.querySelector('.main-tabs');
        if (!mainTabs) return;
        const tabButtons = Array.from(mainTabs.querySelectorAll('.nav-tab[data-tab]'));
        const available = tabButtons.map(b => b.getAttribute('data-tab'));

        tabButtons.forEach(btn => {
            const tab = btn.getAttribute('data-tab');
            const gid = groupOf(tab);
            if (gid) btn.setAttribute('data-group', gid);
        });

        const groupsBar = document.createElement('div');
        groupsBar.className = 'nav-groups';
        groupsBar.setAttribute('role', 'tablist');
        groupsBar.setAttribute('aria-label', 'Dashboard sections');

        NAV_GROUPS.forEach(g => {
            const groupTabs = tabsIn(g.id, available);
            if (!groupTabs.length) return;
            const btn = document.createElement('button');
            btn.type = 'button';
            btn.className = 'nav-group';
            btn.setAttribute('role', 'tab');
            btn.setAttribute('data-group', g.id);
            btn.setAttribute('aria-selected', 'false');
            btn.textContent = g.icon + ' ' + g.label;
            btn.addEventListener('click', function () {
                const target = store.get(g.id);
                let targetBtn = target ? document.getElementById('tab-btn-' + target) : null;
                if (!targetBtn || available.indexOf(target) === -1) {
                    const first = tabsIn(g.id, available)[0];
                    targetBtn = first ? document.getElementById('tab-btn-' + first) : null;
                }
                if (targetBtn) targetBtn.click();
            });
            groupsBar.appendChild(btn);
        });

        mainTabs.parentNode.insertBefore(groupsBar, mainTabs);

        // Sync UI for the tab that may already be active (dashboard.js may have switched first).
        const activeBtn = mainTabs.querySelector('.nav-tab.active[data-tab]');
        const activeTab = activeBtn ? activeBtn.getAttribute('data-tab') : (store.lastTab ? store.lastTab() : null);
        if (activeTab) {
            syncGroupUi(activeTab);
        }
    });
})();
