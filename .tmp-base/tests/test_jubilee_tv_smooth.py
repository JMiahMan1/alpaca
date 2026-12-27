"""What an old TV is slow at is drawing (measured on an LG with webOS 5): the page redraws only what is
different, and the dice are unpacked once and not for every throw."""
from __future__ import annotations

import time

import pytest

pytest.importorskip("playwright.sync_api")

pytestmark = pytest.mark.live  # opens a local socket (the arcade under test)

from arcade import jubilee  # noqa: E402
from tests.test_jubilee_tv_browser import arcade_server, browser  # noqa: E402, F401  (fixtures)


def _table(names=("Ann", "Christopher James", "Cara")):
    made = jubilee.create_room({"name": names[0], "token": "ark"})
    code = made["room"]["code"]
    for name in names[1:]:
        jubilee.join_room(code, {"name": name})
    jubilee.start_match(code, made["player_id"])
    return code, jubilee._rooms[code]


def _open(browser, base, code, query="?lowfx=1"):  # noqa: F811
    page = browser.new_page(viewport={"width": 1920, "height": 1080})
    page.goto(f"{base}/jubilee/tv/{code}{query}")
    page.wait_for_selector(".plr .amt", timeout=8000)
    page.wait_for_timeout(600)
    return page


def test_a_new_amount_changes_one_row_and_builds_nothing_again(arcade_server, browser):  # noqa: F811
    code, room = _table()
    page = _open(browser, arcade_server[1], code)
    page.evaluate("""() => { window.__built = [];
        new MutationObserver((l) => l.forEach((m) => m.addedNodes.forEach((n) => { if (n.nodeType === 1) window.__built.push(n.outerHTML.slice(0, 60)); })))
          .observe(document.querySelector('.tvFrame.left'), {childList: true, subtree: true}); }""")
    room["players"][1]["cash"] += 137
    jubilee._log(room, "Christopher James finds a coin")
    want = "$" + format(room["players"][1]["cash"], ",")
    page.wait_for_function("(w) => document.querySelectorAll('.plr .amt')[1].textContent === w", arg=want, timeout=9000)
    assert page.evaluate("window.__built") == []
    assert page.locator("#tv-event").inner_text().startswith("Christopher James finds")


def test_the_row_on_turn_the_one_away_and_the_one_out_are_right(arcade_server, browser):  # noqa: F811
    code, room = _table()
    page = _open(browser, arcade_server[1], code)
    marks = "() => [...document.querySelectorAll('.players > div')].map((e) => e.className)"
    room["turn"] = 2
    jubilee._log(room, "Cara is next")
    page.wait_for_function("() => document.querySelectorAll('.players > div')[2].classList.contains('turn')", timeout=9000)
    assert [("turn" in m.split()) for m in page.evaluate(marks)] == [False, False, True]
    room["players"][1]["bankrupt"] = True
    jubilee._log(room, "Christopher James is out")
    page.wait_for_function("() => document.querySelectorAll('.players > div')[1].innerText.includes('BANKRUPT')", timeout=9000)
    assert "out" in page.evaluate(marks)[1].split()
    assert "$" not in page.locator(".players > div").nth(1).inner_text()


@pytest.mark.parametrize("people", [4, 8])
def test_the_column_never_runs_under_the_way_back_in(arcade_server, browser, people):  # noqa: F811
    """Somebody's phone goes away and the QR code comes: the rows make room, and nothing is cut."""
    code, room = _table(["Annabelle", "Christopher James", "Cara", "Elizabeth", "Dan", "Finn", "Ruth", "Hal"][:people])
    for p in room["players"]:
        p["last_seen"] = time.time() + 60
    page = _open(browser, arcade_server[1], code)
    room["players"][1]["last_seen"] = time.time() - 300
    jubilee._log(room, "Christopher James puts the phone down")   # an away phone alone sends no news here
    page.wait_for_selector(".fJoin.on img", timeout=9000)
    page.wait_for_timeout(500)
    rows, code_top, bottom = page.evaluate("""() => { const j = document.querySelector('.fJoin').getBoundingClientRect();
        return [document.querySelector('.players').getBoundingClientRect().bottom, j.top, j.bottom]; }""")
    assert rows <= code_top + 1 and bottom <= 1081


@pytest.mark.parametrize("query,tag", [("?lowfx=1", "CANVAS"), ("", "IMG")])
def test_the_dice_come_to_rest_on_what_was_thrown(arcade_server, browser, query, tag):  # noqa: F811
    """The TV's small canvas shows the very same picture as the strip does on every other screen."""
    code, _ = _table()
    page = _open(browser, arcade_server[1], code, query)
    page.evaluate("() => window.__jbStage.showDice({d1: 2, d2: 6})")
    page.wait_for_timeout(1500)
    assert page.evaluate("() => [...document.querySelectorAll('.fdWin')].map((e) => e.firstChild.tagName)") == [tag, tag]
    if tag == "IMG":
        assert page.evaluate("() => [...document.querySelectorAll('.fdStrip')].map((e) => e.alt)") == ["2", "6"]
        return
    same = page.evaluate("""async () => { const out = [];
        for (const cv of document.querySelectorAll('.fdFilm')) {
          const im = new Image(); im.src = '/static/dice/die-' + cv.getAttribute('aria-label') + '.webp'; await im.decode();
          const w = im.naturalWidth / 16, c = document.createElement('canvas'); c.width = cv.width; c.height = cv.height;
          c.getContext('2d').drawImage(im, 15 * w, 0, w, im.naturalHeight, 0, 0, c.width, c.height);
          const a = cv.getContext('2d').getImageData(0, 0, c.width, c.height).data, b = c.getContext('2d').getImageData(0, 0, c.width, c.height).data;
          let off = 0, ink = 0; for (let i = 0; i < a.length; i++) { off += Math.abs(a[i] - b[i]) > 8; ink += a[i] > 0; }
          out.push([cv.getAttribute('aria-label'), off, ink > 10000]); }
        return out; }""")
    assert same == [["2", 0, True], ["6", 0, True]]
