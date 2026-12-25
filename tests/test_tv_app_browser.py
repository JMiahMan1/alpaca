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
