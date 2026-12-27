// Grouped dashboard navigation: pure helpers + DOM wiring.
// Top-level pure logic is exported for node tests; DOM wiring runs only in a browser.
(function () {
    'use strict';

    const NAV_GROUPS = [
        { id: 'models', label: 'Models', icon: '⚡', tabs: ['monitor', 'requests', 'profiles', 'curator'] },
        { id: 'bench', label: 'Benchmarks', icon: '🎯', tabs: ['general', 'shared', 'tests'] },
        { id: 'studios', label: 'Studios', icon: '🎨', tabs: ['sd', 'audio', 'podcast', 'video'] },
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

    function filterViews(query, views) {
        const list = Array.isArray(views) ? views.slice() : [];
        const q = String(query || '').trim().toLowerCase();
        if (!q) return list;
        const words = q.split(/\s+/).filter(Boolean);
        if (!words.length) return list;
        return list.filter(function (v) {
            const hay = ((v && v.title) || '') + ' ' + ((v && v.tab) || '') + ' ' + ((v && v.group) || '');
            const lower = hay.toLowerCase();
            for (let i = 0; i < words.length; i++) {
                if (lower.indexOf(words[i]) === -1) return false;
            }
            return true;
        });
    }

    let store;
    try {
        store = lastTabStore(typeof localStorage !== 'undefined' ? localStorage : null);
    } catch (e) {
        store = lastTabStore(null);
    }

    if (typeof window !== 'undefined') {
        window.alpacaNav = { NAV_GROUPS, groupOf, tabsIn, lastTabStore, initialTab, filterViews, store };
    }

    if (typeof module !== 'undefined' && module.exports) {
        module.exports = { NAV_GROUPS, groupOf, tabsIn, lastTabStore, initialTab, filterViews };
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

    function viewTitleFromButton(btn) {
        const raw = (btn.textContent || '').trim();
        return raw.replace(/^[^\p{L}\p{N}]+/u, '').trim();
    }

    function buildViews(availableButtons) {
        const byTab = {};
        availableButtons.forEach(function (btn) {
            const tab = btn.getAttribute('data-tab');
            if (!tab) return;
            const gid = groupOf(tab);
            const g = NAV_GROUPS.find(function (x) { return x.id === gid; });
            byTab[tab] = {
                tab: tab,
                title: viewTitleFromButton(btn),
                group: g ? g.label : '',
                groupId: gid || ''
            };
        });
        const ordered = [];
        NAV_GROUPS.forEach(function (g) {
            g.tabs.forEach(function (tab) {
                if (byTab[tab]) ordered.push(byTab[tab]);
            });
        });
        availableButtons.forEach(function (btn) {
            const tab = btn.getAttribute('data-tab');
            if (tab && !ordered.find(function (v) { return v.tab === tab; }) && byTab[tab]) {
                ordered.push(byTab[tab]);
            }
        });
        return ordered;
    }

    function isEditableTarget(target) {
        if (!target || !target.tagName) return false;
        const tag = target.tagName.toUpperCase();
        if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT') return true;
        if (target.isContentEditable) return true;
        return false;
    }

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

        // Quick switcher trigger button at the end of the groups row (desktop).
        const switcherTrigger = document.createElement('button');
        switcherTrigger.type = 'button';
        switcherTrigger.className = 'quick-switcher-trigger';
        switcherTrigger.setAttribute('aria-label', 'Go to view (Ctrl K)');
        switcherTrigger.setAttribute('title', 'Go to view (Ctrl K)');
        switcherTrigger.innerHTML = '<span class="quick-switcher-trigger-icon" aria-hidden="true">&#128269;</span><span class="quick-switcher-trigger-text">Go to view</span><kbd class="quick-switcher-kbd">Ctrl K</kbd>';
        // The trigger sits beside the tablist, not inside it: a tablist may hold only tabs.
        const groupsRow = document.createElement('div');
        groupsRow.className = 'nav-groups-row';
        groupsRow.appendChild(groupsBar);
        groupsRow.appendChild(switcherTrigger);

        mainTabs.parentNode.insertBefore(groupsRow, mainTabs);

        // Sync UI for the tab that may already be active (dashboard.js may have switched first).
        const activeBtn = mainTabs.querySelector('.nav-tab.active[data-tab]');
        const activeTab = activeBtn ? activeBtn.getAttribute('data-tab') : (store.lastTab ? store.lastTab() : null);
        if (activeTab) {
            syncGroupUi(activeTab);
        }

        // Quick switcher dialog
        const overlay = document.createElement('div');
        overlay.id = 'quick-switcher';
        overlay.className = 'quick-switcher-overlay';
        overlay.setAttribute('role', 'dialog');
        overlay.setAttribute('aria-modal', 'true');
        overlay.setAttribute('aria-label', 'Go to view');
        overlay.setAttribute('aria-hidden', 'true');

        const backdrop = document.createElement('div');
        backdrop.className = 'quick-switcher-backdrop';

        const panel = document.createElement('div');
        panel.className = 'quick-switcher-panel';

        const inputWrap = document.createElement('div');
        inputWrap.className = 'quick-switcher-input-wrap';

        const inputIcon = document.createElement('span');
        inputIcon.className = 'quick-switcher-icon';
        inputIcon.setAttribute('aria-hidden', 'true');
        inputIcon.textContent = '\u{1F50D}';

        const input = document.createElement('input');
        input.id = 'quick-switcher-input';
        input.className = 'quick-switcher-input';
        input.type = 'text';
        input.placeholder = 'Go to view...';
        input.setAttribute('aria-controls', 'quick-switcher-list');
        input.setAttribute('aria-autocomplete', 'list');
        input.setAttribute('aria-expanded', 'true');
        input.setAttribute('autocomplete', 'off');
        input.setAttribute('spellcheck', 'false');

        inputWrap.appendChild(inputIcon);
        inputWrap.appendChild(input);

        const list = document.createElement('ul');
        list.id = 'quick-switcher-list';
        list.className = 'quick-switcher-list';
        list.setAttribute('role', 'listbox');

        const footer = document.createElement('div');
        footer.className = 'quick-switcher-footer';

        const controlsBtn = document.createElement('button');
        controlsBtn.type = 'button';
        controlsBtn.className = 'btn btn-primary btn-sm quick-switcher-footer-btn';
        controlsBtn.textContent = 'Controls';
        controlsBtn.addEventListener('click', function () {
            closeQuickSwitcher();
            const target = document.getElementById('mobile-sheet-open-controls');
            if (target) target.click();
        });

        const pullBtn = document.createElement('button');
        pullBtn.type = 'button';
        pullBtn.className = 'btn btn-success btn-sm quick-switcher-footer-btn';
        pullBtn.textContent = 'Pull Model';
        pullBtn.addEventListener('click', function () {
            closeQuickSwitcher();
            const target = document.getElementById('mobile-sheet-open-pull');
            if (target) target.click();
        });

        footer.appendChild(controlsBtn);
        footer.appendChild(pullBtn);

        panel.appendChild(inputWrap);
        panel.appendChild(list);
        panel.appendChild(footer);
        overlay.appendChild(backdrop);
        overlay.appendChild(panel);
        document.body.appendChild(overlay);

        let lastFocus = null;
        let currentItems = [];
        let activeIndex = -1;

        function getViews() {
            const btns = Array.from(document.querySelectorAll('.main-tabs .nav-tab[data-tab]'));
            return buildViews(btns);
        }

        function renderList(query) {
            const views = getViews();
            const filtered = filterViews(query, views);
            currentItems = filtered;
            list.innerHTML = '';
            activeIndex = filtered.length > 0 ? 0 : -1;

            let lastGroup = null;
            const showHeadings = String(query || '').trim() === '';
            filtered.forEach(function (v, idx) {
                if (showHeadings && v.group && v.group !== lastGroup) {
                    lastGroup = v.group;
                    const heading = document.createElement('li');
                    heading.className = 'quick-switcher-group';
                    heading.setAttribute('role', 'presentation');
                    heading.textContent = v.group;
                    list.appendChild(heading);
                }
                const li = document.createElement('li');
                li.className = 'quick-switcher-option';
                li.setAttribute('role', 'option');
                li.id = 'quick-switcher-option-' + v.tab;
                li.setAttribute('data-tab', v.tab);
                li.setAttribute('aria-selected', idx === 0 ? 'true' : 'false');

                const title = document.createElement('span');
                title.className = 'quick-switcher-option-title';
                title.textContent = v.title || v.tab;

                const meta = document.createElement('span');
                meta.className = 'quick-switcher-option-group';
                // Under a group heading the group name would only repeat it.
                meta.textContent = showHeadings ? '' : (v.group || '');

                li.appendChild(title);
                li.appendChild(meta);

                li.addEventListener('mousedown', function (ev) {
                    // Prevent input blur before click.
                    ev.preventDefault();
                });
                li.addEventListener('click', function () {
                    activateView(v.tab);
                });
                list.appendChild(li);
            });

            syncActiveOption();
        }

        function syncActiveOption() {
            const options = Array.from(list.querySelectorAll('.quick-switcher-option'));
            options.forEach(function (opt, idx) {
                const isActive = idx === activeIndex;
                opt.classList.toggle('active', isActive);
                opt.setAttribute('aria-selected', isActive ? 'true' : 'false');
            });
            const active = options[activeIndex];
            if (active) {
                input.setAttribute('aria-activedescendant', active.id);
                if (typeof active.scrollIntoView === 'function') {
                    active.scrollIntoView({ block: 'nearest' });
                }
            } else {
                input.removeAttribute('aria-activedescendant');
            }
        }

        function moveActive(delta) {
            if (!currentItems.length) return;
            activeIndex = (activeIndex + delta + currentItems.length) % currentItems.length;
            syncActiveOption();
        }

        function activateView(tab) {
            const btn = document.getElementById('tab-btn-' + tab);
            closeQuickSwitcher();
            if (btn) btn.click();
        }

        function openQuickSwitcher() {
            if (document.body.classList.contains('modal-open')) return;
            if (overlay.classList.contains('open')) return;
            lastFocus = document.activeElement;
            overlay.classList.add('open');
            overlay.setAttribute('aria-hidden', 'false');
            document.body.classList.add('modal-open');
            document.body.style.overflow = 'hidden';
            input.value = '';
            renderList('');
            input.focus();
        }

        function closeQuickSwitcher() {
            if (!overlay.classList.contains('open')) return;
            overlay.classList.remove('open');
            overlay.setAttribute('aria-hidden', 'true');
            document.body.classList.remove('modal-open');
            document.body.style.overflow = '';
            input.value = '';
            list.innerHTML = '';
            currentItems = [];
            activeIndex = -1;
            input.removeAttribute('aria-activedescendant');
            // Let go of the hidden input first: body.focus() does not take focus, so
            // without this, keys typed next would land in the closed switcher.
            input.blur();
            if (lastFocus && lastFocus !== document.body && typeof lastFocus.focus === 'function') {
                lastFocus.focus();
            }
        }

        switcherTrigger.addEventListener('click', function () {
            openQuickSwitcher();
        });

        backdrop.addEventListener('click', function () {
            closeQuickSwitcher();
        });

        input.addEventListener('input', function () {
            renderList(input.value);
        });

        input.addEventListener('keydown', function (e) {
            if (e.key === 'ArrowDown') {
                e.preventDefault();
                moveActive(1);
            } else if (e.key === 'ArrowUp') {
                e.preventDefault();
                moveActive(-1);
            } else if (e.key === 'Enter') {
                e.preventDefault();
                if (activeIndex >= 0 && currentItems[activeIndex]) {
                    activateView(currentItems[activeIndex].tab);
                }
            } else if (e.key === 'Escape') {
                e.preventDefault();
                closeQuickSwitcher();
            }
        });

        overlay.addEventListener('keydown', function (e) {
            if (e.key === 'Escape') {
                e.preventDefault();
                closeQuickSwitcher();
                return;
            }
            // Keep focus inside the dialog while it is open.
            if (e.key === 'Tab') {
                const focusable = Array.from(panel.querySelectorAll('input, button')).filter(function (el) {
                    return el.offsetParent !== null && !el.disabled;
                });
                if (!focusable.length) return;
                const first = focusable[0];
                const last = focusable[focusable.length - 1];
                if (e.shiftKey && document.activeElement === first) {
                    e.preventDefault();
                    last.focus();
                } else if (!e.shiftKey && document.activeElement === last) {
                    e.preventDefault();
                    first.focus();
                }
            }
        });

        document.addEventListener('keydown', function (e) {
            if (e.defaultPrevented) return;
            const key = e.key;
            const isK = key === 'k' || key === 'K';
            if ((e.ctrlKey || e.metaKey) && isK) {
                e.preventDefault();
                if (overlay.classList.contains('open')) {
                    closeQuickSwitcher();
                } else {
                    openQuickSwitcher();
                }
                return;
            }
            if (key === '/' && !e.ctrlKey && !e.metaKey && !e.altKey) {
                if (isEditableTarget(e.target)) return;
                if (overlay.classList.contains('open')) return;
                e.preventDefault();
                openQuickSwitcher();
            }
        });

        // Expose for inline scripts (dock button handler).
        window.alpacaNav.openQuickSwitcher = openQuickSwitcher;
        window.alpacaNav.closeQuickSwitcher = closeQuickSwitcher;
    });
})();
