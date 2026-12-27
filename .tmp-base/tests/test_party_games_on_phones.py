"""Parable Party and Jubilee! on a phone, in a real browser, opened the way the
Jarvis app opens them: edge to edge, with the size of Android's bars passed in.

What went wrong before and must not again: names cut to "Annabel...", the
reaction button lying over a tab, Leave pushed off a narrow screen, "Send it!"
below the screen while the clock runs, a drawn card losing its words sideways.
"""
from __future__ import annotations

import threading

import pytest

sync_playwright = pytest.importorskip("playwright.sync_api").sync_playwright

pytestmark = pytest.mark.own_service  # opens a local socket (the arcade under test)

import arcade.app as arcade_app  # noqa: E402
from arcade import jubilee, party  # noqa: E402

# width, height, and the bars as top,right,bottom,left
PHONES = [
    pytest.param(320, 640, "36,0,48,0", id="small-phone"),
    pytest.param(360, 780, "36,0,48,0", id="phone"),
    pytest.param(412, 915, "36,0,48,0", id="large-phone"),
    pytest.param(780, 360, "24,0,0,40", id="phone-sideways"),
]

# Everything a thumb needs: inside the screen, clear of the bars, big enough, and not under something else.
PROBLEMS = """([selectors, bars]) => {
  const [top, right, bottom, left] = bars, out = [];
  for (const el of document.querySelectorAll(selectors)) {
    const r = el.getBoundingClientRect();
    if (!r.width || !r.height || !el.checkVisibility()) continue;
    const name = (el.innerText || el.getAttribute("aria-label") || el.id).trim().replace(/\\s+/g, " ");
    if (r.left < left - 1 || r.right > innerWidth - right + 1) out.push(name + ": off the side");
    if (r.top < top - 1 || r.bottom > innerHeight - bottom + 1) out.push(name + ": above or below the screen");
    if (r.width < 40 || r.height < 40) out.push(name + ": too small, " + Math.round(r.width) + "x" + Math.round(r.height));
    const hit = document.elementFromPoint(r.left + r.width / 2, r.top + r.height / 2);
    if (hit && hit !== el && !el.contains(hit) && !hit.contains(el)) out.push(name + ": covered by " + (hit.id || hit.className));
  }
  return out;
}"""

CUT_OFF = """(selectors) => [...document.querySelectorAll(selectors)]
  .filter((el) => el.checkVisibility() && el.scrollWidth > el.clientWidth + 1 && getComputedStyle(el).overflowX !== "visible")
  .map((el) => el.innerText)"""


@pytest.fixture
def arcade_server():
    from werkzeug.serving import make_server

    server = make_server("127.0.0.1", 0, arcade_app.app, threaded=True)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()
    for table in (jubilee, party):
        table._rooms.clear()


@pytest.fixture(scope="module")
def browser():
    with sync_playwright() as p:
        found = None
        for kwargs in ({"channel": "chrome"}, {}):
            try:
                found = p.chromium.launch(headless=True, **kwargs)
                break
            except Exception:
                continue
        if found is None:
            pytest.skip("No Chrome or Chromium for Playwright")
        yield found
        found.close()


@pytest.fixture
def play(arcade_server, browser, tmp_path, monkeypatch):
    """Open a family game on a phone as the Jarvis app does; gives the page and the game's own frame."""
    from arcade import family

    for module in (family, arcade_app):
        monkeypatch.setattr(module, "ARCADE_DIR", tmp_path)
        monkeypatch.setattr(module, "GAMES_DIR", tmp_path / "games")
    monkeypatch.setattr(family, "STATE_FILE", tmp_path / "family.json")
    family.sync()
    opened = []

    def _open(slug, width, height, bars):
        context = browser.new_context(viewport={"width": width, "height": height}, is_mobile=True, has_touch=True)
        opened.append(context)
        page = context.new_page()
        page.goto(f"{arcade_server}/play/{slug}?embed=1&player=ANN&name=Ann&safe={bars}")
        page.wait_for_selector("iframe")
        page.wait_for_timeout(500)
        game = next(f for f in page.frames if "/game/" in f.url)
        game.locator("input:visible").first.fill("Annabelle")
        return page, game

    yield _open
    for context in opened:
        context.close()


def _bars(text):
    return [int(v) for v in text.split(",")]


@pytest.mark.parametrize("width,height,bars", PHONES)
def test_jubilee_fits_a_phone(play, width, height, bars):
    page, game = play("family-jubilee", width, height, bars)
    game.get_by_role("button", name="New game").click()
    game.get_by_role("button", name="Begin the match").click()
    game.get_by_role("button", name="Roll the dice").wait_for(timeout=15000)
    page.wait_for_timeout(600)

    controls = "#jb-top button, #jb-action button, #jb-tabs button"
    assert game.evaluate(PROBLEMS, [controls, _bars(bars)]) == []
    assert game.locator("#jb-react").is_visible()
    assert game.evaluate(CUT_OFF, ".jb-pname, .jb-player .st, .jb-pcash") == []
    names = game.locator(".jb-pname").all_inner_texts()
    assert any("Annabelle" in name for name in names)


def test_jubilee_keeps_whose_turn_it_is_in_view_with_a_full_table(play):
    _, game = play("family-jubilee", 320, 640, "36,0,48,0")
    game.get_by_role("button", name="New game").click()
    game.get_by_role("button", name="Begin the match").click()
    game.get_by_role("button", name="Roll the dice").wait_for(timeout=15000)
    seen = game.evaluate("""() => {
      const rail = document.getElementById("jb-players"), one = rail.querySelector(".jb-player");
      for (let i = rail.children.length; i < 6; i++) rail.append(one.cloneNode(true));
      return { wide: Math.min(...[...rail.children].map((c) => c.getBoundingClientRect().width)), scrolls: rail.scrollWidth > rail.clientWidth };
    }""")
    assert seen["scrolls"] and seen["wide"] >= 96, "six players scroll sideways instead of being squeezed"


def test_a_drawn_card_shows_all_its_words_sideways(play):
    _, game = play("family-jubilee", 780, 360, "24,0,0,40")
    words = game.evaluate("""() => {
      const host = document.getElementById("jb-cardreveal"), side = host.querySelector(".jb-cardfront");
      host.classList.add("show");
      document.getElementById("jb-card-verse").textContent = "The year of Jubilee: return every man to his possession, and return every man to his family.";
      return { needs: side.scrollHeight, has: side.clientHeight, screen: innerHeight };
    }""")
    assert words["needs"] <= words["has"] + 1 and words["has"] <= words["screen"]


@pytest.mark.parametrize("width,height,bars", PHONES)
def test_parable_party_can_always_be_sent(play, width, height, bars):
    page, game = play("family-good-word", width, height, bars)
    game.get_by_role("button", name="New game").click()
    game.locator("#gw-start").click()
    game.locator("#gw-answer").wait_for(timeout=20000)
    page.wait_for_timeout(500)

    def problems():
        return game.evaluate("""([check, bars]) => {
          document.querySelector(".gw-prompt").textContent = "After walking out of the fiery furnace without even smelling like smoke, "
            + "Shadrach, Meshach and Abednego gave the king's cook one piece of advice, which was ______.";
          return eval(check)(["#gw-send", bars]);
        }""", [PROBLEMS, _bars(bars)])

    assert problems() == []
    # The keyboard takes the lower half of an upright phone.
    if height > width:
        page.set_viewport_size({"width": width, "height": height // 2 + 60})
        # Android brings the box being typed in into view.
        game.evaluate("() => document.getElementById('gw-answer').scrollIntoView({ block: 'center' })")
        page.wait_for_timeout(300)
        assert game.locator("#gw-send").is_visible()
        assert [p for p in problems() if "screen" in p] == []
