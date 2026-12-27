"""Parable Party, Jubilee! and Checkers on a tablet and a computer, without a TV: several real browsers at one table.

What must not come back: Parable Party as a phone-wide strip in the middle of a large screen, names broken in the
middle ("Annab elle"), a button lying over a card, an empty panel beside the Jubilee! board, "Two on this phone" on
a computer. A phone keeps its own layout (test_party_games_on_phones.py).
"""
from __future__ import annotations

import threading

import pytest

sync_playwright = pytest.importorskip("playwright.sync_api").sync_playwright

pytestmark = pytest.mark.own_service  # opens a local socket (the arcade under test)

import arcade.app as arcade_app  # noqa: E402
from arcade import checkers, jubilee, party  # noqa: E402

TABLET, COMPUTER, UPRIGHT = (1180, 820, True), (1440, 900, False), (820, 1180, True)
NAMES = ["Annabelle", "Christopher", "Grandpa Joe", "Maximilian", "Ben", "Wilhelmina", "Dora", "Alexandria"]

# Words cut or broken inside, things past the edge of the screen, and buttons with something else on top.
FAULTS = """(root) => {
  const out = [];
  for (const el of document.querySelectorAll(root + " *")) {
    if (!el.checkVisibility()) continue;
    const r = el.getBoundingClientRect(), words = (el.innerText || "").trim().slice(0, 30);
    if (r.width && (r.left < -4 || r.right > innerWidth + 4)) out.push("off the side: " + words);
    if (el.scrollWidth > el.clientWidth + 2 && !["visible", "auto", "scroll"].includes(getComputedStyle(el).overflowX)) out.push("cut: " + words);
    if (el.tagName === "BUTTON" && r.top >= 0 && r.bottom <= innerHeight) {
      const hit = document.elementFromPoint(r.left + r.width / 2, r.top + r.height / 2);
      if (hit && hit !== el && !el.contains(hit)) out.push("covered: " + words);
    }
  }
  return [...new Set(out)];
}"""


@pytest.fixture(scope="module")
def browser():
    with sync_playwright() as p:
        for kwargs in ({"channel": "chrome"}, {}):
            try:
                found = p.chromium.launch(headless=True, **kwargs)
                break
            except Exception:
                continue
        else:
            pytest.skip("No Chrome or Chromium for Playwright")
        yield found
        found.close()


@pytest.fixture
def sit_down(browser, tmp_path, monkeypatch):
    """Open a game on a device; gives the game's own frame."""
    from werkzeug.serving import make_server

    from arcade import family

    for module in (family, arcade_app):
        monkeypatch.setattr(module, "ARCADE_DIR", tmp_path)
        monkeypatch.setattr(module, "GAMES_DIR", tmp_path / "games")
    monkeypatch.setattr(family, "STATE_FILE", tmp_path / "family.json")
    monkeypatch.setattr(party, "speech_seconds", lambda *a, **k: 0.2)
    monkeypatch.setattr(party, "synthesize_show_line", lambda *a, **k: None)
    family.sync()
    server = make_server("127.0.0.1", 0, arcade_app.app, threaded=True)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    opened = []

    def _open(slug, device):
        width, height, touch = device
        context = browser.new_context(viewport={"width": width, "height": height}, is_mobile=touch, has_touch=touch)
        opened.append(context)
        page = context.new_page()
        page.goto(f"http://127.0.0.1:{server.server_port}/play/{slug}")
        page.wait_for_selector("iframe")
        page.wait_for_timeout(400)
        return next(f for f in page.frames if "/game/" in f.url)

    yield _open
    for context in opened:
        context.close()
    server.shutdown()
    for table in (jubilee, party, checkers):
        table._rooms.clear()


def _box(frame, selector):
    """Where it is on the screen. A redraw can replace it between finding and measuring, so look again."""
    found = frame.locator(selector).first
    for _ in range(20):
        found.wait_for()
        box = found.bounding_box()
        if box:
            return box
    raise AssertionError(f"{selector} never stays on the screen")


def test_parable_party_uses_the_whole_of_a_large_screen(sit_down):
    screens = [sit_down("family-good-word", d) for d in (TABLET, COMPUTER, UPRIGHT)]
    for frame, name in zip(screens, NAMES, strict=False):
        frame.locator("#gw-name").fill(name)
        assert frame.evaluate(FAULTS, "#gw-screen") == []
        rows = frame.locator(".gw-av").evaluate_all("els => new Set(els.map(e => e.offsetTop)).size")
        assert rows == 2, "every look can be seen, in two rows"
    host = screens[0]
    host.locator("#gw-host").click()
    host.locator("#gw-start").wait_for()
    code = host.locator(".gw-roomcode .v").inner_text()
    for frame in screens[1:]:
        frame.locator("#gw-code").fill(code)
        frame.locator("#gw-join").click()
        frame.locator(".gw-roomcode").wait_for()
        assert frame.evaluate(FAULTS, "#gw-app") == []
    for frame, (width, _, _) in zip(screens, (TABLET, COMPUTER, UPRIGHT), strict=True):
        assert _box(frame, "#gw-screen")["width"] >= min(1100, width * 0.8)
    sound = _box(host, '#fk-hud [aria-label="Sound on or off"]')
    card = _box(host, ".gw-half:last-child > :first-child")
    assert card["y"] >= sound["y"] + sound["height"], "the sound button lies over a card"

    host.locator("#gw-start").click()
    for frame in screens:
        frame.locator("#gw-answer:enabled").wait_for(timeout=15000)
        assert frame.evaluate(FAULTS, "#gw-screen") == []
        assert frame.locator(".gw-man").count() == 3 and frame.locator(".gw-man.ready").count() == 0
    question, answer = _box(host, ".gw-prompt"), _box(host, "#gw-answer")
    assert answer["x"] > question["x"] + question["width"], "the answer belongs beside the question"

    # Somebody types while another is done: the tick appears and the half-written word stays.
    screens[1].locator("#gw-answer").press_sequentially("a basket of f")
    host.locator("#gw-answer").fill("two very tired camels")
    host.locator("#gw-send").click()
    host.get_by_text("Sealed!").wait_for()
    screens[1].locator(".gw-man.ready").wait_for()
    screens[1].locator("#gw-answer").press_sequentially("igs")
    assert screens[1].locator("#gw-answer").input_value() == "a basket of figs"
    assert host.locator(".gw-players").is_hidden(), "everybody is shown once, not twice"
    app = host.locator("#gw-app")
    assert app.evaluate("e => e.scrollHeight <= e.clientHeight + 2")


@pytest.mark.parametrize("kind", ["in_order", "pair_up"])
def test_the_lock_button_is_in_reach_in_the_sorting_and_matching_rounds(sit_down, kind):
    sizes = (TABLET, COMPUTER, UPRIGHT, (360, 640, True))
    screens = [sit_down("family-good-word", d) for d in sizes]
    host = screens[0]
    for frame, name in zip(screens, NAMES, strict=False):
        frame.locator("#gw-name").fill(name)
    host.locator("#gw-host").click()
    host.locator("#gw-start").wait_for()
    code = host.locator(".gw-roomcode .v").inner_text()
    for frame in screens[1:]:
        frame.locator("#gw-code").fill(code)
        frame.locator("#gw-join").click()
        frame.locator(".gw-roomcode").wait_for()
    party._rooms[code]["prepared_schedule"] = [kind] * party.TOTAL_ROUNDS
    host.locator("#gw-start").click()
    for frame, (_, height, _) in zip(screens, sizes, strict=True):
        frame.locator(".gw-cell:enabled").first.wait_for(timeout=15000)
        cells = frame.locator("[data-ord]:enabled") if kind == "in_order" else frame.locator("[data-left]:enabled")
        for _ in range(cells.count() if kind == "in_order" else 1):
            cells.first.click()
        lock = _box(frame, "#gw-race-lock")
        assert lock["y"] >= 0 and lock["y"] + lock["height"] <= height, f"below the screen at {height}: {lock}"
        assert frame.evaluate(FAULTS, "#gw-screen .gw-lockrow") == []
    if kind == "in_order":
        host.locator("#gw-race-lock:enabled").click()
        host.get_by_text("Locked in!").wait_for()


def test_parable_party_on_a_phone_keeps_its_own_layout(sit_down):
    frame = sit_down("family-good-word", (360, 780, True))
    frame.locator("#gw-name").fill("Anna")
    frame.locator("#gw-host").click()
    frame.locator("#gw-start").click()
    frame.locator("#gw-answer:enabled").wait_for(timeout=15000)
    question, answer = _box(frame, ".gw-prompt"), _box(frame, "#gw-answer")
    assert answer["y"] > question["y"] and abs(answer["x"] - question["x"]) < 20
    assert frame.locator("#gw-people").is_hidden()


@pytest.mark.parametrize("device,people", [(TABLET, 4), (TABLET, 8), (COMPUTER, 8)])
def test_jubilee_names_stay_whole_and_the_panel_tells_about_the_others(sit_down, device, people):
    frame = sit_down("family-jubilee", device)
    frame.locator("#jb-name").fill(NAMES[0])
    frame.locator("#jb-create").click()
    frame.locator("#jb-start").wait_for()
    code = next(iter(jubilee._rooms))
    for name in NAMES[1:people]:
        jubilee.join_room(code, {"name": name})
    frame.wait_for_function("n => document.body.innerText.includes(n)", arg=NAMES[people - 1])
    frame.locator("#jb-start").click()
    frame.locator(".jb-pname").nth(people - 1).wait_for()
    frame.wait_for_timeout(800)
    broken = frame.locator(".jb-pname").evaluate_all("""els => els.filter(e => {
      const word = document.createRange(), text = e.firstChild, first = text.textContent.trim().split(" ")[0];
      word.setStart(text, 0); word.setEnd(text, first.length);
      return word.getClientRects().length > 1;
    }).map(e => e.innerText)""")
    assert broken == []
    talk = frame.locator(".jb-table")
    assert talk.is_visible() and "No land yet" in talk.inner_text()
    assert talk.locator(".jb-other").count() == people - 1
    assert frame.locator("#jb-tabbody").bounding_box()["height"] > 150


def test_checkers_names_the_device_in_your_hands(sit_down):
    assert sit_down("family-checkers", COMPUTER).get_by_text("Two on this computer").is_visible()
    assert sit_down("family-checkers", TABLET).get_by_text("Two on this tablet").is_visible()
    assert sit_down("family-checkers", (360, 740, True)).get_by_text("Two on this phone").is_visible()
