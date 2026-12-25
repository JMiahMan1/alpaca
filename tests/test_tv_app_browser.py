"""The TV app in a real browser: the remote reaches the game list, and every game shows its board."""
from __future__ import annotations

import threading

import pytest

sync_playwright = pytest.importorskip("playwright.sync_api").sync_playwright

pytestmark = pytest.mark.live  # opens a local socket (the arcade under test)

import arcade.app as arcade_app  # noqa: E402
from arcade import checkers  # noqa: E402

TV = "Mozilla/5.0 (Web0S; Linux/SmartTV) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/68.0.3440.106 Safari/537.36 WebAppManager"


@pytest.fixture
def base():
    from werkzeug.serving import make_server

    server = make_server("127.0.0.1", 0, arcade_app.app, threaded=True)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()


@pytest.fixture
def page():
    with sync_playwright() as p:
        browser = None
        for kwargs in ({"channel": "chrome"}, {}):
            try:
                browser = p.chromium.launch(headless=True, **kwargs)
                break
            except Exception:
                continue
        if browser is None:
            pytest.skip("No Chrome or Chromium for Playwright")
        page = browser.new_page(viewport={"width": 1920, "height": 1080}, user_agent=TV)
        page.set_default_timeout(8000)
        page.problems = []
        page.on("pageerror", lambda e: page.problems.append(str(e)))
        yield page
        browser.close()


def test_the_remote_reaches_the_game_list_after_the_apps_own_page_took_the_focus(base, page):
    page.route("**/api/tv-home/games", lambda r: r.fulfill(json={"games": [
        {"game": g, "title": t, "who": "2 players", "about": t, "stage": "/x/", "art": {}} for g, t in (("jubilee", "One"), ("party", "Two"))]}))
    page.route("**/app-shell", lambda r: r.fulfill(content_type="text/html", body=f'<button id="own">own</button><iframe id="f" src="{base}/tv-home" width="1900" height="1000"></iframe>'))
    page.goto(base + "/app-shell")
    home = page.frame_locator("#f")
    home.locator(".game.selected").wait_for()
    page.focus("#own")
    page.wait_for_timeout(1200)
    page.keyboard.press("ArrowRight")
    assert "Two" in home.locator(".game.selected").inner_text()


def test_checkers_shows_its_board_and_both_players(base, page):
    room = checkers.create_room(name="Ann", initials="AN", device_id="a1")["room"]
    checkers.join_room(room["code"], name="Ben", initials="BE", device_id="b2")
    page.goto(f"{base}/checkers/tv/{room['code']}")
    page.wait_for_function("document.querySelectorAll('#board .chip').length === 24")
    seats = page.inner_text("#side")
    assert "Ann" in seats and "Ben" in seats and page.problems == []


def test_parable_party_fills_the_screen_and_counts_on_after_the_podium(base, page):
    names = ["Annabelle", "Ben", "Christopher James", "Dorothea", "Elizabeth", "Finn", "Ruth", "Hal"]
    players = [{"player_id": f"p{i}", "name": n, "avatar": "*", "score": 900 - i * 100, "is_bot": False} for i, n in enumerate(names)]
    room = {"code": "RUTH", "match_id": "m1", "round": 1, "total_rounds": 7, "players": players, "options": [],
            "prompt": {"title": "Proverbs", "prompt": "King Solomon asked for wisdom, but what he wanted most was a quiet ______."}}
    page.route("**/api/party/rooms/RUTH*", lambda r: r.fulfill(json={"success": True, "room": room}))
    for phase, count in (("lobby", 8), ("writing", 2), ("writing", 8), ("finished", 8)):
        room.update(phase=phase, status=phase, players=players[:count])
        page.goto(f"{base}/tv/RUTH")
        page.wait_for_selector(".fitbox .player, .fitbox .podium")
        page.wait_for_timeout(600)
        top, bottom, wide = page.evaluate("""() => { const m = document.getElementById('main').getBoundingClientRect(),
            b = document.querySelector('.fitbox').getBoundingClientRect(); return [b.top - m.top, m.bottom - b.bottom, b.width / m.width]; }""")
        assert top >= -1 and bottom >= -1 and wide > 0.97, (phase, count, top, bottom, wide)
    assert "4." in page.inner_text(".board .line") and page.problems == []


# A TV as LG makes it: it remembers the name a page registered, also when that page is gone, and refuses it to the next.
LG_TV = """() => {
  window.asked = [];
  window.PalmServiceBridge = function () {};
  window.PalmServiceBridge.prototype.call = function (uri, text) {
    const what = JSON.parse(text), names = JSON.parse(localStorage.getItem("names") || "[]");
    if (uri.endsWith("/registerScreenSaverRequest")) {
      if (names.includes(what.clientName)) return this.onservicecallback('{"returnValue":false,"errorCode":"-3"}');
      localStorage.setItem("names", JSON.stringify(names.concat(what.clientName)));
      this.onservicecallback('{"returnValue":true,"subscribed":true}');
      window.startScreensaver = () => this.onservicecallback('{"state":"Active","timestamp":"7"}');
    } else window.asked.push(what);
  };
}"""


def test_the_screensaver_stays_away_during_a_game_also_when_the_app_is_opened_again(base, page):
    from test_tv_home import APP_ID, _data_members, _run_build

    app = _data_members(_run_build(f"{base}/tv-home"))[f"usr/palm/applications/{APP_ID}/index.html"].decode()
    page.route("**/app", lambda r: r.fulfill(content_type="text/html", body=app))
    page.add_init_script(f"({LG_TV})()")
    for _start in range(2):
        page.goto(base + "/app")
        page.evaluate("window.startScreensaver()")
        page.evaluate("window.postMessage({ familyGames: 'playing' }, '*')")
        page.wait_for_timeout(200)
        page.evaluate("window.startScreensaver()")
        menu, game = page.evaluate("window.asked")
        assert menu["ack"] is True and game["ack"] is False, "the menu may rest, a game may not"
        assert game["timestamp"] == "7" and game["clientName"].startswith(APP_ID)
