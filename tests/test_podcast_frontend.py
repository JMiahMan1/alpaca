"""Behavioural tests for the Podcast Studio panel in dashboard.js + index.html.

The panel is the only place the two podcast routes are actually driven: it
decides which host pair is active, which voice each host speaks with, which
saved voice (if any) it is cloned from, and how deep the bed is ducked. A
mismatch between what this sends and what the routes accept is invisible until
a user clicks Render and gets a 400 or, worse, a mix with the wrong voices.

So these tests do the same thing tests/test_dashboard_frontend.py does - slice
the shipped source, run it in `node`, and assert on the request it builds -
plus structural assertions tying the ids the JS reads to the ids the template
declares, which is the other way this wiring silently rots.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
JS_PATH = ROOT / "web" / "static" / "js" / "dashboard.js"
HTML_PATH = ROOT / "web" / "templates" / "index.html"
JS = JS_PATH.read_text()
HTML = HTML_PATH.read_text()


def _slice(start_marker: str, end_marker: str) -> str:
    start = JS.index(start_marker)
    end = JS.index(end_marker)
    assert start < end, f"{start_marker!r} must precede {end_marker!r}"
    return JS[start:end]


SLICE_PODCAST = _slice(
    "// ═══════════════════════════ PODCAST STUDIO ═══════════════════════════",
    "function wirePodcastStudio() {",
)


def run_js(code: str) -> str:
    node = shutil.which("node")
    if not node:
        pytest.skip("Node.js required for dashboard frontend behavior tests")
    script = """
const assert = require('node:assert/strict');
const log = [];
""" + code + """
process.stdout.write(log.join('\\n'));
"""
    result = subprocess.run([node, "-e", script], capture_output=True, text=True, timeout=15)
    assert result.returncode == 0, result.stdout + result.stderr
    return result.stdout


# --------------------------------------------------------------------------
# The panel is wired into the SPA
# --------------------------------------------------------------------------


def test_dashboard_js_parses():
    node = shutil.which("node")
    if not node:
        pytest.skip("Node.js required for dashboard frontend behavior tests")
    assert subprocess.run([node, "--check", str(JS_PATH)], capture_output=True, text=True).returncode == 0


def test_the_tab_button_and_view_exist():
    assert 'id="tab-btn-podcast"' in HTML
    assert 'id="view-podcast"' in HTML


def test_the_tab_button_comes_after_audio_and_before_docs():
    nav = HTML[HTML.index('id="tab-btn-audio"') : HTML.index('id="tab-btn-docs"')]
    assert 'id="tab-btn-podcast"' in nav, "the Podcast tab should sit between Audio Studio and API Docs"


def test_switch_tab_deactivates_hides_and_activates_the_podcast_tab():
    body = JS[JS.index("function switchTab(tabName)") : JS.index("tabBtnMonitor.addEventListener")]
    assert "tabBtnPodcast.classList.remove('active')" in body
    assert "viewPodcast.classList.add('d-none')" in body
    assert "tabName === 'podcast'" in body
    assert "viewPodcast.classList.remove('d-none')" in body
    assert "loadPodcastStatus()" in body


def test_the_tab_button_has_a_click_handler():
    assert "tabBtnPodcast.addEventListener('click', () => switchTab('podcast'));" in JS


def test_every_id_the_podcast_js_reads_is_declared_in_the_template():
    """The failure mode this catches: a renamed id makes the panel silently
    do nothing rather than error, because every lookup goes through
    `getElementById` and a null is handled."""
    declared = {m for m in _IDS_IN_TEMPLATE}
    referenced = {m for m in _IDS_IN_JS}
    assert referenced <= declared, f"dashboard.js reads ids the template never declares: {sorted(referenced - declared)}"


_IDS_IN_TEMPLATE = set()
for _token in HTML.split('id="')[1:]:
    _IDS_IN_TEMPLATE.add(_token.split('"')[0])

_IDS_IN_JS = set()
for _line in JS.splitlines():
    for _quoted in ("podcastEl('", "getElementById('podcast"):
        if _quoted in _line:
            _IDS_IN_JS.add(_line.split(_quoted)[1].split("'")[0])
            break


def test_the_ids_check_actually_found_something():
    assert len(_IDS_IN_JS) >= 15
    assert "podcast-script" in _IDS_IN_JS
    assert "view-podcast" in _IDS_IN_JS


# --------------------------------------------------------------------------
# collectPodcastRequest - the payload the routes actually accept
# --------------------------------------------------------------------------


# A minimal DOM stand-in. happy-dom/jsdom are not dependencies, and pulling one
# in to assert a dozen ids would be a heavier test than the code it covers.
# QUERY_MAP maps a selector to the elements querySelectorAll should return; an
# absent selector yields [] (the panel treats that as "no such controls").
_DOM = """
const _els = {};
const mk = (id) => ({ id, value: '', textContent: '', style: {}, dataset: {}, classList: { contains: () => false },
    innerHTML: '', children: [], options: [], disabled: false,
    appendChild(c) { this.children.push(c); return c; },
    append(...cs) { for (const c of cs) this.children.push(c); },
    addEventListener() {} });
const IDS = %s;
for (const id of IDS) _els[id] = mk(id);
const QUERY_MAP = %s;
globalThis.document = {
    hidden: false,
    getElementById: id => _els[id] || null,
    querySelector: () => _els['view-podcast'],
    querySelectorAll: sel => (QUERY_MAP[sel] || []),
    createElement: () => mk('tmp'),
};
"""

_PODCAST_IDS = [
    "podcast-status-chip", "podcast-pair", "podcast-engine", "podcast-bed", "podcast-duck", "podcast-duck-val",
    "podcast-hosts", "podcast-hosts-meta", "podcast-sting", "podcast-topic", "podcast-words",
    "podcast-script", "podcast-script-meta", "podcast-player", "podcast-download",
    "podcast-player-box", "podcast-output-empty", "podcast-render-meta", "podcast-warnings",
    "view-podcast", "btn-podcast-draft", "btn-podcast-render",
]


def podcast_js(body: str, query_map: dict[str, list[dict]] | None = None) -> str:
    """The shipped podcast source over a scripted DOM, then `body`."""
    return SLICE_PODCAST + (_DOM % (json.dumps(_PODCAST_IDS), json.dumps(query_map or {}))) + body


def _collect(*scripted) -> str:
    """Run collectPodcastRequest() and return its payload as JSON text.

    Accepts either ``_collect(query_map, body)`` or the same two as one tuple.
    ``query_map`` maps the selectors collectPodcastRequest reads to the
    elements they should find (clone/voice selects, how textareas, ref
    selects); an omitted map means the panel finds none of them.
    """
    if len(scripted) == 1 and isinstance(scripted[0], tuple):
        scripted = scripted[0]
    query_map, body = scripted
    return run_js(podcast_js(body, query_map) + "\nlog.push(JSON.stringify(__RESULT__));\n")


def _render_hosts(body: str) -> str:
    return run_js(podcast_js(body) + "\nlog.push(JSON.stringify(__OUT__));\n")


def test_the_request_carries_the_script_the_pair_and_the_bed():
    out = _collect((
            {
                "#podcast-hosts select.js-podcast-clone": [
                    {"dataset": {"slot": "a"}, "value": ""},
                    {"dataset": {"slot": "b"}, "value": ""},
                ],
            },
            """
_els['podcast-script'].value = 'ADA: hi\\nROWAN: hello';
_els['podcast-pair'].value = 'duo_warm';
_els['podcast-bed'].value = 'lofi_calm';
_els['podcast-duck'].value = '18';
_els['podcast-sting'].value = '';
const __RESULT__ = collectPodcastRequest();
""",
        )
    )
    body = json.loads(out)
    assert body == {
        "script": "ADA: hi\nROWAN: hello",
        "pair_id": "duo_warm",
        "tts_engine": "kokoro",
        "bed_preset": "lofi_calm",
        "duck_db": 18,
        "voice_profiles": {},
        "voice_overrides": {},
        "return_data_uri": True,
    }


def test_a_chosen_clone_is_keyed_the_way_host_roster_reads_it():
    """host_roster() looks up host_clone_<pair>_<slot> where slot is "a" or
    "b". Sending an index, or a bare profile id, attaches no clone at all --
    silently, because the host still speaks, just in the wrong voice."""
    out = _collect((
            {
                "#podcast-hosts select.js-podcast-clone": [
                    {"dataset": {"slot": "a"}, "value": "ada-a1b2c3"},
                    {"dataset": {"slot": "b"}, "value": "rowan-d4e5f6"},
                ],
            },
            """
_els['podcast-script'].value = 'x';
_els['podcast-pair'].value = 'duo_bright';
const __RESULT__ = collectPodcastRequest();
""",
        )
    )
    assert json.loads(out)["voice_profiles"] == {
        "host_clone_duo_bright_a": "ada-a1b2c3",
        "host_clone_duo_bright_b": "rowan-d4e5f6",
    }


def test_an_empty_clone_select_sends_nothing_rather_than_an_empty_id():
    out = _collect((
            {
                "#podcast-hosts select.js-podcast-clone": [
                    {"dataset": {"slot": "a"}, "value": ""},
                    {"dataset": {"slot": "b"}, "value": "only-b"},
                ],
            },
            "_els['podcast-script'].value='x';_els['podcast-pair'].value='duo_deep';const __RESULT__=collectPodcastRequest();",
        )
    )
    assert json.loads(out)["voice_profiles"] == {"host_clone_duo_deep_b": "only-b"}


def test_a_sting_prompt_is_included_only_when_typed():
    blank = _collect((
            {},
            "_els['podcast-script'].value='x';_els['podcast-sting'].value='   ';const __RESULT__=collectPodcastRequest();",
        )
    )
    assert "sting_prompt" not in json.loads(blank)

    typed = _collect((
            {},
            "_els['podcast-script'].value='x';_els['podcast-sting'].value=' warm motif ';"
            "const __RESULT__=collectPodcastRequest();",
        )
    )
    assert json.loads(typed)["sting_prompt"] == "warm motif"


def test_the_panel_asks_for_a_data_uri_so_the_player_never_carries_a_megabyte_of_base64_in_json():
    out = _collect(({}, "_els['podcast-script'].value='x';const __RESULT__=collectPodcastRequest();"))
    assert json.loads(out)["return_data_uri"] is True


def test_the_duck_depth_is_a_number_not_a_string():
    """Flask does not coerce a form field here; a string would reach
    float() fine but would also make duck_db=0 indistinguishable from
    duck_db="" in the JSON the route stores."""
    out = _collect(({}, "_els['podcast-script'].value='x';_els['podcast-duck'].value='7';const __RESULT__=collectPodcastRequest();"))
    assert json.loads(out)["duck_db"] == 7


# --------------------------------------------------------------------------
# podcastVoiceGender - the cross-gender clone guard
# --------------------------------------------------------------------------


def test_kokoro_prefixes_carry_the_gender_openvoice_needs():
    out = run_js(
        SLICE_PODCAST
        + """
const out = {};
for (const v of ['af_heart','am_michael','bf_emma','bm_george','af_sky'])
    out[v] = podcastVoiceGender(v);
log.push(JSON.stringify(out));
"""
    )
    assert json.loads(out) == {"af_heart": "f", "am_michael": "m", "bf_emma": "f", "bm_george": "m", "af_sky": "f"}


def test_an_unknown_or_blank_voice_has_no_gender_rather_than_guessing_one():
    out = run_js(
        SLICE_PODCAST
        + """
log.push(JSON.stringify([podcastVoiceGender(''), podcastVoiceGender('custom_profile'),
                         podcastVoiceGender(null), podcastVoiceGender('xx_thing')]));
"""
    )
    assert json.loads(out) == ["", "", "", ""]


def test_the_voice_gender_helper_matches_the_mixers_own_prefix_table():
    """A typo in either copy means the panel offers a cross-gender clone the
    mixer will then warn about at render time, which is a wasted render."""
    mixer = (ROOT / "web" / "podcast_mixer.py").read_text()
    body = mixer[matcher.start() : matcher.start() + 900] if (matcher := __import__("re").search(r"def voice_gender\(", mixer)) else ""
    for prefix in ("am", "bm", "af", "bf"):
        assert f'v.startswith("{prefix}")' in body, f"voice_gender no longer recognises {prefix}_*"
    assert 'return "m"' in body and 'return "f"' in body

    # And the JS agrees with it on the same four families.
    out = run_js(
        SLICE_PODCAST
        + """
const out = {};
for (const v of ['af_heart','am_michael','bf_emma','bm_george','a_f','xaf_heart'])
    out[v] = podcastVoiceGender(v);
log.push(JSON.stringify(out));
"""
    )
    assert json.loads(out) == {"af_heart": "f", "am_michael": "m", "bf_emma": "f", "bm_george": "m", "a_f": "", "xaf_heart": ""}


# --------------------------------------------------------------------------
# renderPodcastHosts - what the roster actually feeds
# --------------------------------------------------------------------------


def test_the_roster_is_filtered_by_pair_id_from_the_voices_route():
    """The roster is a flat list on /api/podcast/voices, not a dict keyed by
    pair on /api/podcast/status."""
    out = run_js(
        SLICE_PODCAST
        + """
_podcastVoices = { roster: [
    { pair_id: 'duo_warm', slot: 'a', name: 'Ada', voice: 'af_nicole', role: 'host' },
    { pair_id: 'duo_warm', slot: 'b', name: 'Rowan', voice: 'am_michael', role: 'cohost' },
    { pair_id: 'duo_deep', slot: 'a', name: 'Vera', voice: 'af_heart', role: 'host' },
]};
const r = podcastRosterFor('duo_warm');
log.push(JSON.stringify(r.map(h => h.name)));
"""
    )
    assert json.loads(out) == ["Ada", "Rowan"]


def test_an_unknown_pair_yields_an_empty_roster_rather_than_every_host():
    out = run_js(
        SLICE_PODCAST
        + """
_podcastVoices = { roster: [{ pair_id: 'duo_warm', slot: 'a', name: 'Ada' }] };
log.push(JSON.stringify(podcastRosterFor('nope')));
"""
    )
    assert json.loads(out) == []


def test_a_roster_with_no_voices_route_loaded_is_empty_and_does_not_throw():
    out = run_js(
        SLICE_PODCAST
        + """
_podcastVoices = null;
log.push(JSON.stringify(podcastRosterFor('duo_warm')));
"""
    )
    assert json.loads(out) == []


def test_a_cross_gender_clone_option_is_labelled_rather_than_silently_offered():
    """OpenVoice transfers timbre badly across genders, so the label is the
    only thing standing between the user and a two-minute render that sounds
    wrong."""
    out = _render_hosts(
        """
_podcastVoices = { saved_profiles: [{ id: 'p1', name: 'Mira', gender: 'f' }, { id: 'p2', name: 'Tom', gender: 'm' }],
                       roster: [
        { pair_id: 'duo_warm', slot: 'a', name: 'Ada', voice: 'af_nicole', role: 'host', source_gender: 'f' },
        { pair_id: 'duo_warm', slot: 'b', name: 'Rowan', voice: 'am_michael', role: 'cohost', source_gender: 'm' },
] };
_podcastStatus = { audio: { voices: ['af_nicole', 'am_michael'] } };
_els['podcast-pair'].value = 'duo_warm';
_els['podcast-duck'].value = '20';
renderPodcastHosts();
const __OUT__ = _els['podcast-hosts'].children[0].children[2].children.map(o => o.textContent);
"""
    )
    labels = json.loads(out)
    assert labels[0] == "No clone (Kokoro)"
    # Ada speaks af_nicole (f): Mira is same-gender, Tom is not.
    assert labels[1] == "Mira"
    assert "cross-gender" in labels[2] and "Tom" in labels[2]


def test_the_duck_slider_label_tracks_the_slider():
    out = _render_hosts(
        """
_podcastVoices = { roster: [] };
_podcastStatus = null;
_els['podcast-pair'].value = 'duo_warm';
_els['podcast-duck'].value = '9';
renderPodcastHosts();
const __OUT__ = _els['podcast-duck-val'].textContent;
"""
    )
    assert json.loads(out) == "9 dB"


def test_a_missing_roster_says_so_instead_of_leaving_an_empty_box():
    out = _render_hosts(
        """
_podcastVoices = { roster: [], saved_profiles: [] };
_podcastStatus = null;
_els['podcast-pair'].value = 'duo_warm';
_els['podcast-duck'].value = '20';
renderPodcastHosts();
const __OUT__ = _els['podcast-hosts'].children[0].textContent;
"""
    )
    assert "roster" in json.loads(out).lower()


# --------------------------------------------------------------------------
# No inline handlers, and the panel is a real form of input
# --------------------------------------------------------------------------


def test_the_podcast_panel_adds_no_inline_event_handlers():
    """The applyAnalysisRec ReferenceError (Phase 2) came from an inline
    onclick reaching for a closure-scoped function; nothing new should be
    wired that way."""
    start = HTML.index('id="view-podcast"')
    end = HTML.index('id="view-requests"')
    panel = HTML[start:end]
    assert "onclick=" not in panel
    assert "onchange=" not in panel


def test_the_panel_has_a_topic_box_a_script_box_and_both_buttons():
    start = HTML.index('id="view-podcast"')
    end = HTML.index('id="view-requests"')
    panel = HTML[start:end]
    for needed in (
        'id="podcast-topic"',
        'id="podcast-words"',
        'id="podcast-script"',
        'id="btn-podcast-draft"',
        'id="btn-podcast-render"',
        'id="podcast-pair"',
        'id="podcast-bed"',
        'id="podcast-duck"',
        'id="podcast-sting"',
        'id="podcast-player"',
        'id="podcast-download"',
        'id="podcast-warnings"',
    ):
        assert needed in panel, f"missing {needed}"


def test_the_script_placeholder_shows_the_tag_syntax_the_parser_resolves():
    panel = HTML[HTML.index('id="view-podcast"') : HTML.index('id="view-requests"')]
    assert "HOST A:" in panel and "HOST B:" in panel


def test_the_duck_slider_bounds_match_the_mixers_duck_range():
    mixer = (ROOT / "web" / "podcast_mixer.py").read_text()
    start = mixer.index("DEFAULT_DUCK_DB")
    assert '20.0' in mixer[start : start + 40]
    panel = HTML[HTML.index('id="view-podcast"') : HTML.index('id="view-requests"')]
    assert 'id="podcast-duck" min="6" max="30"' in panel
    assert 'value="20"' in panel


# --------------------------------------------------------------------------
# which model writes the script
# --------------------------------------------------------------------------
#
# The route used to send the literal string "default" to the proxy, which
# resolved it as a model name and 404'd. It now asks for the loaded model and
# refuses when none is loaded, so the panel has to show that state rather than
# offer a button that cannot work.

_STATUS_BODY = """
const _status = __STATUS__;
const _btn = _els['btn-podcast-draft'];
globalThis.fetch = async (url) => {
    if (String(url).indexOf('/api/podcast/status') !== -1) {
        return { ok: true, status: 200, json: async () => _status };
    }
    if (String(url).indexOf('/api/podcast/voices') !== -1) {
        return { ok: true, status: 200, json: async () => ({ saved_profiles: [], roster: [] }) };
    }
    return { ok: true, status: 200, json: async () => ({}) };
};
// refreshPodcastStatus is async, so its continuations run in microtasks -
// AFTER run_js's trailing write. Write the result from inside the async body
// instead of pushing to `log`, or every assertion would read an empty string.
(async () => {
    await refreshPodcastStatus();
    process.stdout.write(JSON.stringify({
        chip: _els['podcast-status-chip'].textContent,
        draft_disabled: _btn.disabled,
        draft_title: _btn.title,
    }));
})();
"""


def _run_status(status: dict) -> dict:
    """Drive refreshPodcastStatus() against a scripted /api/podcast/status."""
    body = _STATUS_BODY.replace("__STATUS__", json.dumps(status))
    return json.loads(run_js(podcast_js(body)))


def _ok_status(**over) -> dict:
    base = {"audio": {"online": True}, "proxy": {"online": True},
            "target_sample_rate": 24000, "host_pairs": [], "bed_presets": []}
    base.update(over)
    return base


def test_the_panel_says_which_model_will_draft():
    out = _run_status(_ok_status(draft_model="ornith-1-5-9b-q4-k-m"))
    assert "drafts with ornith-1-5-9b-q4-k-m" in out["chip"]


def test_the_panel_warns_when_no_model_is_loaded():
    out = _run_status(_ok_status(draft_model=None))
    assert "no model loaded" in out["chip"]


def test_the_draft_button_is_disabled_when_there_is_no_model_to_draft_with():
    """A 409 on click is correct; a button that offers it anyway is a lie."""
    out = _run_status(_ok_status(draft_model=None))
    assert out["draft_disabled"] is True
    assert "Load one from the sidebar" in out["draft_title"]


def test_the_draft_button_is_enabled_when_a_model_is_loaded():
    out = _run_status(_ok_status(draft_model="x:y"))
    assert out["draft_disabled"] is False
    assert "Write the script with x:y" in out["draft_title"]


def test_the_status_handler_never_disables_draft_while_claiming_success():
    out = _run_status(_ok_status(draft_model=None))
    assert "audio ✓ · proxy ✓ ·" not in out["chip"], (
        "the ok chip must not claim everything works while drafting is impossible"
    )


# --------------------------------------------------------------------------
# Breeze TTS 2 engine controls - the panel must offer them without breaking
# the Kokoro path, and must not hardcode Kokoro-only wording
# --------------------------------------------------------------------------


def test_the_engine_selector_offers_breeze_and_kokoro_and_defaults_to_breeze_when_online():
    out = run_js(
        podcast_js(
            """
_podcastStatus = { breeze: { online: true } };
fillPodcastEngineSelect();
const sel = _els['podcast-engine'];
log.push(JSON.stringify({
    options: sel.children.map(o => ({ value: o.value, disabled: o.disabled })),
    selected: sel.value,
}));
"""
        )
    )
    data = json.loads(out)
    assert [o["value"] for o in data["options"]] == ["breeze", "kokoro"]
    assert data["options"][0]["disabled"] is False, "Breeze is online, so it must be selectable"
    assert data["selected"] == "breeze", "Breeze is the default when it is available"


def test_the_engine_selector_disables_breeze_and_defaults_to_kokoro_when_offline():
    out = run_js(
        podcast_js(
            """
_podcastStatus = { breeze: { online: false } };
fillPodcastEngineSelect();
const sel = _els['podcast-engine'];
log.push(JSON.stringify({
    breeze_disabled: sel.children[0].disabled,
    selected: sel.value,
}));
"""
        )
    )
    data = json.loads(out)
    assert data["breeze_disabled"] is True, "an unavailable Breeze must not be selectable"
    assert data["selected"] == "kokoro", "Kokoro is the fallback default"


def test_render_hosts_shows_breeze_controls_when_breeze_is_selected():
    out = _render_hosts(
        """
_podcastVoices = { saved_profiles: [{ id: 'p1', name: 'Mira', ref_b64: 'ZmFrZQ==' }, { id: 'p2', name: 'NoRef' }],
                   roster: [
    { pair_id: 'duo_warm', slot: 'a', name: 'Ada', voice: 'af_nicole', role: 'host', how: 'A warm woman' },
] };
_podcastStatus = { audio: { voices: ['af_nicole'] } };
_els['podcast-pair'].value = 'duo_warm';
_els['podcast-engine'].value = 'breeze';
_els['podcast-duck'].value = '20';
renderPodcastHosts();
const __OUT__ = {
    classes: _els['podcast-hosts'].children[0].children.map(c => c.className),
    how_value: _els['podcast-hosts'].children[0].children[1].value,
    ref_options: _els['podcast-hosts'].children[0].children[2].children.map(o => o.value),
};
"""
    )
    data = json.loads(out)
    assert "js-podcast-how" in data["classes"], "Breeze needs an editable how description"
    assert "js-podcast-ref" in data["classes"], "Breeze needs a saved voice reference picker"
    assert "js-podcast-voice" not in data["classes"], "the Kokoro voice select belongs to fast mode"
    assert data["how_value"] == "A warm woman", "the curated description pre-fills the editor"
    assert data["ref_options"] == ["", "p1"], "only saved voices that carry reference audio are offered"


def test_render_hosts_shows_kokoro_controls_when_kokoro_is_selected():
    out = _render_hosts(
        """
_podcastVoices = { saved_profiles: [], roster: [
    { pair_id: 'duo_warm', slot: 'a', name: 'Ada', voice: 'af_nicole', role: 'host' },
] };
_podcastStatus = { audio: { voices: ['af_nicole'] } };
_els['podcast-pair'].value = 'duo_warm';
_els['podcast-engine'].value = 'kokoro';
_els['podcast-duck'].value = '20';
renderPodcastHosts();
const __OUT__ = _els['podcast-hosts'].children[0].children.map(c => c.className);
"""
    )
    classes = json.loads(out)
    assert "js-podcast-voice" in classes, "Kokoro fast mode keeps the voice picker"
    assert "js-podcast-clone" in classes, "Kokoro fast mode keeps the OpenVoice clone picker"
    assert "js-podcast-how" not in classes, "the Breeze description belongs to the lifelike engine"


def test_collect_sends_the_engine_and_the_kokoro_voice_overrides():
    """The brief is explicit: the selected Kokoro voice must actually ride in
    the request, not just the clone profiles."""
    out = _collect((
            {
                "#podcast-hosts select.js-podcast-voice": [
                    {"dataset": {"slot": "a"}, "value": "af_heart"},
                    {"dataset": {"slot": "b"}, "value": "am_adam"},
                ],
            },
            """
_els['podcast-script'].value = 'x';
_els['podcast-pair'].value = 'duo_deep';
_els['podcast-engine'].value = 'kokoro';
const __RESULT__ = collectPodcastRequest();
""",
        )
    )
    body = json.loads(out)
    assert body["tts_engine"] == "kokoro"
    assert body["voice_overrides"] == {
        "host_voice_duo_deep_a": "af_heart",
        "host_voice_duo_deep_b": "am_adam",
    }
    assert "voice_hows" not in body, "the Breeze description only rides with Breeze"
    assert "voice_refs" not in body


def test_collect_sends_breeze_hows_and_refs_when_breeze_is_selected():
    out = _collect((
            {
                "#podcast-hosts textarea.js-podcast-how": [
                    {"dataset": {"slot": "a"}, "value": "A brisk, cheerful woman"},
                ],
                "#podcast-hosts select.js-podcast-ref": [
                    {"dataset": {"slot": "b"}, "value": "p1"},
                ],
            },
            """
_els['podcast-script'].value = 'x';
_els['podcast-pair'].value = 'duo_warm';
_els['podcast-engine'].value = 'breeze';
const __RESULT__ = collectPodcastRequest();
""",
        )
    )
    body = json.loads(out)
    assert body["tts_engine"] == "breeze"
    assert body["voice_hows"] == {"host_how_duo_warm_a": "A brisk, cheerful woman"}
    assert body["voice_refs"] == {"host_ref_duo_warm_b": {"profile_id": "p1"}}


def test_the_panel_wording_does_not_hardcode_kokoro_as_the_only_voice():
    """The header and the bed meta used to say 'Kokoro' as if it were the only
    engine; with Breeze present the wording must not exclude it."""
    panel = HTML[HTML.index('id="view-podcast"') : HTML.index('id="view-requests"')]
    assert "Breeze" in panel, "the panel should mention Breeze TTS 2"
    # The bed meta text is built in JS; it must not claim the bed matches
    # Kokoro specifically any more.
    assert "to match Kokoro" not in JS


def test_the_engine_selector_id_is_declared_in_the_template():
    assert 'id="podcast-engine"' in HTML
