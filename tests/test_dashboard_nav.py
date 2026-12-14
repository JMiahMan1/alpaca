import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
NAV_JS = ROOT / "web/static/js/nav.js"
INDEX_HTML = ROOT / "web/templates/index.html"


def run_node(code):
    node = shutil.which("node")
    if not node:
        pytest.skip("Node.js required for dashboard nav frontend tests")
    script = (
        "const assert = require('node:assert/strict');\n"
        f"const nav = require({json.dumps(str(NAV_JS))});\n"
        "(async () => {\n" + code + "\n})().catch(e => { console.error(e); process.exit(1); });"
    )
    result = subprocess.run([node, "-e", script], capture_output=True, text=True, timeout=10)
    assert result.returncode == 0, result.stdout + result.stderr


def test_every_tab_has_exactly_one_group():
    run_node(
        """
const tabs = ['monitor','requests','profiles','curator','general','shared','tests','sd','audio','podcast','docs','whats-new'];
for (const tab of tabs) {
  const groups = nav.NAV_GROUPS.filter(g => g.tabs.includes(tab));
  assert.equal(groups.length, 1, tab + ' should belong to exactly one group');
  assert.equal(nav.groupOf(tab), groups[0].id);
}
assert.equal(nav.NAV_GROUPS.length, 4);
assert.deepEqual(nav.NAV_GROUPS.map(g => g.id), ['models','bench','studios','help']);
"""
    )


def test_tabs_in_filters_by_availability():
    run_node(
        """
const available = ['monitor','requests','profiles','curator','general','shared','tests','sd','audio','podcast','docs'];
assert.deepEqual(nav.tabsIn('help', available), ['docs']);
assert.deepEqual(nav.tabsIn('models', available), ['monitor','requests','profiles','curator']);
assert.deepEqual(nav.tabsIn('missing', available), []);
"""
    )


def test_store_remembers_per_group_and_overall_and_handles_throwing_storage():
    run_node(
        """
const mem = { getItem(k) { return Object.prototype.hasOwnProperty.call(this, k) ? this[k] : null; }, setItem(k, v) { this[k] = String(v); } };
const store = nav.lastTabStore(mem);
assert.equal(store.get('models'), 'monitor');
assert.equal(store.lastTab(), null);
store.set('requests');
assert.equal(store.get('models'), 'requests');
assert.equal(store.lastTab(), 'requests');
store.set('shared');
assert.equal(store.get('bench'), 'shared');
assert.equal(store.get('models'), 'requests');
assert.equal(store.lastTab(), 'shared');
store.set('docs');
assert.equal(store.get('help'), 'docs');
assert.equal(store.lastTab(), 'docs');

const throwing = { getItem() { throw new Error('boom'); }, setItem() { throw new Error('boom'); } };
const safe = nav.lastTabStore(throwing);
assert.equal(safe.get('models'), 'monitor');
assert.equal(safe.lastTab(), null);
assert.doesNotThrow(() => safe.set('general'));
"""
    )


def test_initial_tab_prefers_hash_then_last_then_monitor():
    run_node(
        """
const available = ['monitor','requests','profiles','curator','general','shared','tests','sd','audio','podcast','docs'];
const store = nav.lastTabStore({ getItem() { return null; }, setItem() {} });
assert.equal(nav.initialTab('curator', available, store), 'curator');
assert.equal(nav.initialTab('whats-new', available, store), 'monitor');
assert.equal(nav.initialTab('unknown', available, store), 'monitor');
assert.equal(nav.initialTab('', available, store), 'monitor');

const remembered = nav.lastTabStore({ getItem(k) { return k === 'alpaca-nav-last' ? 'podcast' : null; }, setItem() {} });
assert.equal(nav.initialTab('', available, remembered), 'podcast');
assert.equal(nav.initialTab('bogus', available, remembered), 'podcast');
assert.equal(nav.initialTab('audio', available, remembered), 'audio');

const stale = nav.lastTabStore({ getItem(k) { return k === 'alpaca-nav-last' ? 'whats-new' : null; }, setItem() {} });
assert.equal(nav.initialTab('', available, stale), 'monitor');
"""
    )


def test_index_html_loads_nav_after_dashboard_and_tabs_belong_to_groups():
    html = INDEX_HTML.read_text()
    dash_pos = html.find("js/dashboard.js")
    nav_pos = html.find("js/nav.js")
    assert dash_pos != -1
    assert nav_pos != -1
    assert dash_pos < nav_pos

    # Parse tab names from .main-tabs buttons.
    main_tabs = re.findall(r'<button[^>]+class="nav-tab"[^>]+data-tab="([^"]+)"', html)
    assert main_tabs, 'expected main tab buttons'

    nav_source = NAV_JS.read_text()
    for tab in main_tabs:
        # each tab name should appear in NAV_GROUPS definition
        assert f"'{tab}'" in nav_source, f'{tab} missing from nav.js'

    # Ensure every main tab is assigned to exactly one group via pure function (node).
    tab_list = json.dumps(main_tabs)
    run_node(
        f"""
const tabs = {tab_list};
for (const tab of tabs) {{
  const groups = nav.NAV_GROUPS.filter(g => g.tabs.includes(tab));
  assert.equal(groups.length, 1, tab + ' should have exactly one group');
}}
"""
    )


def test_old_mobile_nav_state_names_are_gone():
    html = INDEX_HTML.read_text()
    assert 'SUBNAV_GROUPS' not in html
    assert 'lastStudioTab' not in html
    assert 'lastBenchTab' not in html

def test_filter_views_empty_query_returns_all_in_group_order():
    run_node(
        """
const views = [
  { tab: 'monitor', title: 'System Monitor', group: 'Models' },
  { tab: 'requests', title: 'Request Monitor', group: 'Models' },
  { tab: 'profiles', title: 'Model Profiles', group: 'Models' },
  { tab: 'curator', title: 'Curator', group: 'Models' },
  { tab: 'general', title: 'General Benchmarks', group: 'Benchmarks' },
  { tab: 'shared', title: 'SharedLLM Benchmarks', group: 'Benchmarks' },
  { tab: 'tests', title: 'Test Browser', group: 'Benchmarks' },
  { tab: 'sd', title: 'Image Studio', group: 'Studios' },
  { tab: 'audio', title: 'Audio Studio', group: 'Studios' },
  { tab: 'podcast', title: 'Podcast Studio', group: 'Studios' },
  { tab: 'docs', title: 'API Docs', group: 'Help' },
  { tab: 'whats-new', title: "What's New", group: 'Help' }
];
const out = nav.filterViews('', views);
assert.deepEqual(out.map(v => v.tab), views.map(v => v.tab));
assert.equal(out.length, 12);
"""
    )


def test_filter_views_matches_title_tab_or_group_label_and_empty_result():
    run_node(
        """
const views = [
  { tab: 'monitor', title: 'System Monitor', group: 'Models' },
  { tab: 'requests', title: 'Request Monitor', group: 'Models' },
  { tab: 'profiles', title: 'Model Profiles', group: 'Models' },
  { tab: 'curator', title: 'Curator', group: 'Models' },
  { tab: 'general', title: 'General Benchmarks', group: 'Benchmarks' },
  { tab: 'shared', title: 'SharedLLM Benchmarks', group: 'Benchmarks' },
  { tab: 'tests', title: 'Test Browser', group: 'Benchmarks' },
  { tab: 'sd', title: 'Image Studio', group: 'Studios' },
  { tab: 'audio', title: 'Audio Studio', group: 'Studios' },
  { tab: 'podcast', title: 'Podcast Studio', group: 'Studios' },
  { tab: 'docs', title: 'API Docs', group: 'Help' },
  { tab: 'whats-new', title: "What's New", group: 'Help' }
];

const aud = nav.filterViews('aud', views);
assert.deepEqual(aud.map(v => v.tab), ['audio']);
assert.equal(aud[0].title, 'Audio Studio');

const benchShared = nav.filterViews('bench shared', views);
assert.deepEqual(benchShared.map(v => v.tab), ['shared']);

const none = nav.filterViews('zzzz-no-match', views);
assert.deepEqual(none, []);
"""
    )


def test_index_html_keeps_mobile_sheet_controls():
    html = INDEX_HTML.read_text()
    assert 'id="mobile-dock-more-btn"' in html
    assert 'id="mobile-sheet-open-controls"' in html
