"""The Jubilee TV stage in a real browser: it fits the screen, every space has
the same look, the pieces move along the board, a landing card comes up, and
a dropped connection says "Reconnecting" instead of ending the game.

Skips cleanly where Playwright or Chrome/Chromium is not installed (like
test_smoke_playwright); run it with ``pip install playwright`` and either
``playwright install chromium`` or a local Google Chrome.
"""
from __future__ import annotations

import threading
import time

import pytest

sync_playwright = pytest.importorskip("playwright.sync_api").sync_playwright

pytestmark = pytest.mark.live  # opens a local socket (the arcade under test)

import arcade.app as arcade_app  # noqa: E402
from arcade import jubilee  # noqa: E402


@pytest.fixture
def arcade_server():
    from werkzeug.serving import make_server

    server = make_server("127.0.0.1", 0, arcade_app.app, threaded=True)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield server, f"http://127.0.0.1:{server.server_port}"
    server.shutdown()
    jubilee._clear_rooms()


@pytest.fixture
def browser():
    with sync_playwright() as p:
        b = None
        for kwargs in ({"channel": "chrome"}, {}):
            try:
                b = p.chromium.launch(headless=True, **kwargs)
                break
            except Exception:
                continue
        if b is None:
            pytest.skip("No Chrome or Chromium for Playwright")
        yield b
        b.close()


def _room():
    made = jubilee.create_room({"name": "Ann"})
    code, pid = made["room"]["code"], made["player_id"]
    jubilee.start_match(code, pid)
    return code, pid


@pytest.mark.parametrize("size", [(960, 540), (1920, 1080)])
def test_the_tv_board_fits_and_every_space_looks_the_same(arcade_server, browser, size):
    _, base = arcade_server
    code, _ = _room()
    page = browser.new_page(viewport={"width": size[0], "height": size[1]})
    page.goto(f"{base}/jubilee/tv/{code}")
    page.wait_for_selector(".tvZoom > svg text", timeout=8000)
    page.wait_for_timeout(600)
    fit = page.evaluate("""() => {
        const r = document.scrollingElement;
        const rect = document.querySelector('.tvPlay').getBoundingClientRect();
        return { sh: r.scrollHeight, ih: innerHeight, sw: r.scrollWidth, iw: innerWidth,
                 left: rect.left, right: rect.right, top: rect.top, bottom: rect.bottom };
    }""")
    assert fit["sh"] <= fit["ih"] + 1 and fit["sw"] <= fit["iw"] + 1
    assert fit["left"] >= 0 and fit["top"] >= 0 and fit["right"] <= fit["iw"] + 1 and fit["bottom"] <= fit["ih"] + 1
    tiles = page.evaluate("() => document.querySelectorAll('.tvZoom > svg > g[transform]').length")
    assert tiles >= 40
    sizes = page.evaluate("""() => [...document.querySelectorAll('.tvZoom > svg text.tl')].map(t => +t.getAttribute('font-size'))""")
    # Bigger type for the couch: flat names 24, side names 22, two-line names
    # 21.6, flat prices 27, side prices 25; only the longest names shrink (to ~17.5+).
    assert len(sizes) >= 50 and len(set(sizes)) <= 14 and min(sizes) >= 17.5 and max(sizes) <= 28, f"one look on every space, got {sorted(set(sizes))}"
    assert "'s turn" in page.inner_text(".tvCenter")
    assert "Ann" in page.inner_text(".tvFrame.left") and code in page.inner_text(".tvFrame.left")


def test_a_roll_moves_the_piece_along_and_shows_where_it_landed(arcade_server, browser):
    _, base = arcade_server
    code, pid = _room()
    page = browser.new_page(viewport={"width": 960, "height": 540})
    page.goto(f"{base}/jubilee/tv/{code}")
    page.wait_for_selector(".tvZoom > svg text", timeout=8000)
    page.evaluate("""() => {
        window.__seen = new Set();
        const tok = () => document.querySelector('.tvTok');
        (function loop() { const t = tok(); if (t) window.__seen.add(t.style.transform); requestAnimationFrame(loop); })();
    }""")
    out = jubilee.roll(code, pid)
    steps = out["room"]["last_roll"]["d1"] + out["room"]["last_roll"]["d2"]
    page.wait_for_timeout(2600 + steps * 300)  # the dice land first
    positions = page.evaluate("() => window.__seen.size")
    # A card on the space it reached can send it on (to the Dungeon, or more
    # than 12 spaces, which the page jumps straight to), so count hops only
    # when the piece ended where the dice put it.
    if out["room"]["you"]["position"] == steps:
        assert positions > steps * 3, f"the piece hopped through {positions} positions for {steps} spaces"
    landed_on = jubilee.SPACES[out["room"]["you"]["position"]]
    if landed_on.get("price"):
        page.wait_for_selector("#tv-land.on", timeout=4000)
        assert landed_on["name"] in page.inner_text("#tv-land")


def test_a_card_that_sends_a_piece_on_lets_it_walk_first_and_then_fly(arcade_server, browser):
    """The piece vanished here and stood there; now it walks the dice, the card is read, it flies and lands."""
    _, base = arcade_server
    code, _pid = _room()
    page = browser.new_page(viewport={"width": 960, "height": 540})
    page.goto(f"{base}/jubilee/tv/{code}")
    page.wait_for_selector(".tvZoom > svg text", timeout=8000)
    page.evaluate("""() => {
        window.__at = [];
        const tok = document.querySelector('.tvTok');
        (function loop() { const m = new DOMMatrix(getComputedStyle(tok).transform); window.__at.push([m.e, m.f]); requestAnimationFrame(loop); })();
    }""")
    with jubilee._lock:
        room = jubilee._rooms[code]
        me = room["players"][0]
        room["last_roll"] = {"d1": 3, "d2": 4, "doubles": False, "n": 900}
        room["last_card"] = {"n": 900, "deck": "scripture", "seat": 0, "player": me["name"], "quote": "Go up", "ref": "", "effect": "Go to the New Jerusalem"}
        me["position"], room["updated_at"] = 39, time.time()
    page.wait_for_selector("#tv-land.on", timeout=12000)
    assert jubilee.SPACES[39]["name"] in page.inner_text("#tv-land")
    path = page.evaluate("() => window.__at")
    board = page.evaluate("() => { const r = document.querySelector('.tvZoom').getBoundingClientRect(); return [r.width, r.height]; }")
    assert min(x for x, _ in path) < board[0] * 0.5, "it walked the seven places the dice said first"
    middle = [1 for x, y in path if board[0] * 0.3 < x < board[0] * 0.8 and board[1] * 0.15 < y < board[1] * 0.75]
    assert len(middle) > 3, "it flew over the board"


def test_a_lost_connection_says_reconnecting_instead_of_game_over(arcade_server, browser):
    server, base = arcade_server
    code, _ = _room()
    page = browser.new_page(viewport={"width": 960, "height": 540})
    page.goto(f"{base}/jubilee/tv/{code}")
    page.wait_for_selector(".tvZoom > svg text", timeout=8000)
    server.shutdown()
    page.wait_for_selector("#tv-reconnect.on", timeout=12000)
    assert "GAME OVER" not in page.inner_text("body").upper()
    time.sleep(0.1)


_FIT = """(sel) => {
  const out = [];
  document.querySelectorAll(sel).forEach((g, idx) => {
    const rect = g.querySelector(':scope > rect'); if (!rect) return;
    const x = +rect.getAttribute('x'), y = +rect.getAttribute('y'), w = +rect.getAttribute('width'), h = +rect.getAttribute('height');
    g.querySelectorAll(':scope > text, :scope > circle, :scope > ellipse, :scope > g').forEach(el => {
      if (el.getAttribute('display') === 'none' || el.getAttribute('fill') === 'none') return;
      let b; try { b = el.getBBox(); } catch (e) { return; }
      if (!b.width && !b.height) return;
      const m = el.transform && el.transform.baseVal.consolidate ? el.transform.baseVal.consolidate() : null;
      if (m) { const k = m.matrix; b = { x: k.e + b.x * k.a, y: k.f + b.y * k.d, width: b.width * k.a, height: b.height * k.d }; }
      if (b.x < x + 1.5 || b.x + b.width > x + w - 1.5 || b.y < y + 1.5 || b.y + b.height > y + h - 1.5)
        out.push(idx + ': ' + el.tagName + ' ' + (el.textContent || '').slice(0, 20));
    });
  });
  return out;
}"""


def test_every_space_keeps_its_words_and_picture_inside_its_box(arcade_server, browser):
    _, base = arcade_server
    code, _ = _room()
    page = browser.new_page(viewport={"width": 960, "height": 540})
    page.goto(f"{base}/jubilee/tv/{code}")
    page.wait_for_selector(".tvZoom > svg text", timeout=8000)
    page.wait_for_timeout(500)
    spill = page.evaluate(_FIT, ".tvZoom > svg > g[transform]")
    assert spill == [], f"spilling out of their spaces: {spill}"


_LG_UA = ("Mozilla/5.0 (Web0S; Linux/SmartTV) AppleWebKit/537.36 (KHTML, like Gecko) "
          "Chrome/68.0.3440.106 Safari/537.36 WebAppManager")


@pytest.mark.parametrize("ua,query,expect", [(_LG_UA, "", True), (_LG_UA, "?lowfx=0", False), (None, "?lowfx=1", True), (None, "", False)])
def test_low_power_mode_on_webos_flat_card_and_the_loop_sleeps(arcade_server, browser, ua, query, expect):
    _, base = arcade_server
    code, pid = _room()
    ctx = browser.new_context(viewport={"width": 960, "height": 540}, **({"user_agent": ua} if ua else {}))
    page = ctx.new_page()
    page.add_init_script("""(() => { window.__frames = 0; const raf = window.requestAnimationFrame.bind(window);
        window.requestAnimationFrame = (f) => raf((t) => { window.__frames++; f(t); }); })()""")
    page.goto(f"{base}/jubilee/tv/{code}{query}")
    page.wait_for_selector(".tvZoom > svg text", timeout=8000)
    assert page.evaluate("() => document.documentElement.classList.contains('lowfx')") is expect
    # Idle, the frame loop stops instead of running for the whole game.
    page.wait_for_timeout(1500)
    before = page.evaluate("() => window.__frames")
    page.wait_for_timeout(700)
    assert page.evaluate("() => window.__frames") == before, "the frame loop kept running with nothing moving"
    page.evaluate("""() => window.__jbStage.flyCard({deck: 'parable', player: 'Ann', quote: 'Seek and ye shall find', ref: 'Matthew 7:7', effect: 'Collect $50'})""")
    page.wait_for_selector("#tv-card.on .face.front", timeout=2000)
    assert (page.locator("#tv-card .face.back").count() == 0) is expect
    if expect:
        flat = page.evaluate("""() => [getComputedStyle(document.querySelector('.flyCard')).perspective,
            getComputedStyle(document.querySelector('.flyCard .face.front')).transform,
            getComputedStyle(document.querySelector('.cSign')).animationName]""")
        assert flat == ["none", "none", "none"]
    # A roll still moves the piece (and wakes the loop).
    jubilee.roll(code, pid)
    page.wait_for_timeout(1500)
    assert page.evaluate("() => window.__frames") > before
    ctx.close()


def test_a_trade_and_the_winner_are_shown_big_enough_for_the_whole_room(arcade_server, browser):
    _, base = arcade_server
    code, _ = _room()
    room = jubilee._rooms[code]
    page = browser.new_page(viewport={"width": 1280, "height": 720})
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.goto(f"{base}/jubilee/tv/{code}")
    page.wait_for_selector(".tvZoom > svg text", timeout=8000)
    page.wait_for_timeout(400)
    with jubilee._lock:
        room["props"][1]["owner"], room["props"][39]["owner"] = 0, 1
        side = {"cash": 0, "spaces": [], "jail_cards": 0}
        jubilee._execute_trade(room, {"from": 0, "to": 1, "offer": {**side, "cash": 150, "spaces": [1]}, "ask": {**side, "spaces": [39]}})
    page.wait_for_selector(".tvDeal", timeout=8000)
    told = page.inner_text(".tvDeal")
    assert "$150" in told and jubilee.SPACES[1]["name"] in told and jubilee.SPACES[39]["name"] in told
    with jubilee._lock:
        room["players"][0]["name"] = "Christopher Alexander"
        room["winner"], room["status"], room["result"] = 0, "finished", "kingdom"
    page.wait_for_selector(".podium", timeout=8000)
    page.evaluate("() => document.getAnimations().forEach(a => { if (a.effect.getComputedTiming().endTime < Infinity) a.finish() })")
    wide = page.evaluate("() => [...document.querySelectorAll('.finish *')].filter(e => e.clientWidth && e.scrollWidth > e.clientWidth + 2).map(e => e.textContent)")
    small = page.evaluate("() => [...document.querySelectorAll('.finish *')].filter(e => !e.children.length && e.textContent.trim() && parseFloat(getComputedStyle(e).fontSize) < innerHeight * .022).map(e => e.textContent)")
    main = page.evaluate("() => { const m = document.querySelector('#tv-main'); return m.scrollHeight - m.clientHeight }")
    assert (wide, small, errors) == ([], [], []) and main <= 1, (wide, small, errors, main)


@pytest.mark.parametrize("people", [2, 4, 5, 8])
def test_the_code_to_come_back_is_square_and_whole(arcade_server, browser, people):
    _, base = arcade_server
    made = jubilee.create_room({"name": "Annabelle", "token": "ark"})
    code = made["room"]["code"]
    for i in range(1, people):
        jubilee.join_room(code, {"name": ["", "Christopher", "Cara", "Dan", "Elizabeth", "Finn", "Ruth", "Hal"][i]})
    jubilee.start_match(code, made["player_id"])
    jubilee._rooms[code]["players"][1]["last_seen"] = time.time() - 300
    page = browser.new_page(viewport={"width": 1920, "height": 1080})
    page.goto(f"{base}/jubilee/tv/{code}")
    page.wait_for_selector(".fJoin.on img", timeout=8000)
    page.wait_for_timeout(500)
    wide, high, bottom = page.evaluate("""() => { const q = document.querySelector('.fJoin.on img').getBoundingClientRect();
        return [q.width, q.height, document.querySelector('.fJoin').getBoundingClientRect().bottom]; }""")
    assert abs(wide - high) < 1 and high >= 90 and bottom <= 1081


def test_nothing_lies_over_the_winners_name(arcade_server, browser):
    _, base = arcade_server
    made = jubilee.create_room({"name": "Ann"})
    code = made["room"]["code"]
    others = [jubilee.join_room(code, {"name": n})["player_id"] for n in ("Ben", "Cara")]
    jubilee.start_match(code, made["player_id"])
    page = browser.new_page(viewport={"width": 1920, "height": 1080})
    page.goto(f"{base}/jubilee/tv/{code}")
    page.wait_for_selector(".tvZoom > svg text", timeout=8000)
    jubilee.leave_room(code, others[0])
    page.wait_for_selector(".tvHd.bankrupt", timeout=8000)
    jubilee.leave_room(code, others[1])
    page.wait_for_selector(".stRow.winner", timeout=8000)
    page.wait_for_timeout(700)
    assert page.locator(".tvHd").count() == 0


@pytest.mark.parametrize(("lands_on", "rent", "shown"), [(1, 50, ["$1,650"]), (6, 50, ["$1,700", "$1,650"]), (0, 0, ["$1,700"])])
def test_jubilee_pays_on_the_corner_and_the_rent_comes_after(arcade_server, browser, lands_on: int, rent: int, shown: list[str]):
    """Both used to arrive together at the end of the walk: +$150, which nobody at the table could explain."""
    _, base = arcade_server
    code, _pid = _room()
    with jubilee._lock:
        jubilee._rooms[code]["players"][0]["position"] = 36
    # A headless browser streams to a TV and gets no effects; this one is the TV itself.
    page = browser.new_page(viewport={"width": 960, "height": 540}, user_agent="Mozilla/5.0 (X11; Linux x86_64) Chrome/120.0.0.0 Safari/537.36")
    page.goto(f"{base}/jubilee/tv/{code}")
    page.wait_for_selector(".tvZoom > svg text", timeout=8000)
    page.wait_for_timeout(600)
    page.evaluate("""() => {
        window.__cash = []; window.__words = [];
        (function loop() {
            const c = document.querySelector('.plr .amt'), last = window.__cash[window.__cash.length - 1];
            if (c && c.textContent !== last) window.__cash.push(c.textContent);
            for (const e of document.querySelectorAll('body *')) if (!e.children.length && /^[+-]\\$\\d+$/.test(e.textContent) && !window.__words.includes(e.textContent)) window.__words.push(e.textContent);
            requestAnimationFrame(loop);
        })();
    }""")
    with jubilee._lock:
        room = jubilee._rooms[code]
        me = room["players"][0]
        steps = lands_on + 4
        room["last_roll"] = {"d1": steps // 2, "d2": steps - steps // 2, "doubles": False, "n": 900}
        jubilee._log(room, f"{me['name']} passes Jubilee! and collects $200")
        me["position"], me["cash"], room["updated_at"] = lands_on, 1500 + 200 - rent, time.time()
    page.wait_for_timeout(5500)
    seen = page.evaluate("() => window.__cash")
    assert seen == ["$1,500", *shown], seen
    words = page.evaluate("() => window.__words")
    assert words == ["+$200"] + ([f"-${rent}"] if rent else []), words


def test_a_piece_never_covers_the_name_of_its_place(arcade_server, browser):
    """All forty places, eight pieces at a time: a name somebody reads from the sofa stays free."""
    _, base = arcade_server
    page = browser.new_page(viewport={"width": 1920, "height": 1080})
    covered = []
    for first in range(5):
        made = jubilee.create_room({"name": "P0"})
        code = made["room"]["code"]
        for n in range(1, 8):
            jubilee.join_room(code, {"name": f"P{n}"})
        jubilee.start_match(code, made["player_id"])
        with jubilee._lock:
            for n, player in enumerate(jubilee._rooms[code]["players"]):
                player["position"] = first + 5 * n
        page.goto(f"{base}/jubilee/tv/{code}")
        page.wait_for_function("document.querySelectorAll('.tvTok').length === 8", timeout=8000)
        page.wait_for_timeout(500)
        covered += page.evaluate("""() => {
          const names = [...document.querySelectorAll('.tvZoom > svg > g[transform] text')].map(t => [t.textContent, t.getBoundingClientRect()]).filter(t => t[1].width);
          return [...document.querySelectorAll('.tvTok')].flatMap(tok => {
            const t = tok.getBoundingClientRect(), r = t.width * 25 / 60, cx = t.left + t.width / 2, cy = t.top + t.height / 2;
            return names.filter(([, b]) => {
              // A line box is taller than its capitals: only the letters count.
              const dx = Math.max(b.left - cx, 0, cx - b.right), dy = Math.max(b.top + b.height * .25 - cy, 0, cy - b.bottom + b.height * .25);
              return dx * dx + dy * dy < r * r;
            }).map(n => n[0]).filter(n => n !== '?');  // the question mark is that place's picture
          });
        }""")
    assert covered == []


def test_houses_the_inn_and_the_mortgage_stamp_stay_inside_their_places(arcade_server, browser):
    _, base = arcade_server
    code, _ = _room()
    with jubilee._lock:
        room, n = jubilee._rooms[code], 0
        for i, space in enumerate(jubilee.SPACES):
            if space.get("price"):
                prop = jubilee._prop(room, i)
                prop["owner"], prop["mortgaged"] = 0, n % 3 == 2
                if space["kind"] == "street" and not prop["mortgaged"]:
                    prop["houses"] = 4 + n % 2
                n += 1
        room["updated_at"] = time.time()
    page = browser.new_page(viewport={"width": 1920, "height": 1080})
    page.goto(f"{base}/jubilee/tv/{code}")
    page.wait_for_selector(".tvZoom > svg text", timeout=8000)
    page.wait_for_function("[...document.querySelectorAll('.tvZoom > svg text')].some(t => t.textContent === 'MORTGAGED' && t.getBoundingClientRect().width)")
    out = page.evaluate("""() => [...document.querySelectorAll('.tvZoom > svg > g[transform]')].flatMap((g, i) => {
      const box = g.querySelector(':scope > rect').getBoundingClientRect();
      return [...g.querySelectorAll('path, text, rect')].map(e => e.getBoundingClientRect()).filter(b => b.width &&
        (b.left < box.left - 1 || b.right > box.right + 1 || b.top < box.top - 1 || b.bottom > box.bottom + 1)).map(() => i);
    })""")
    assert out == []
