"""A tap that closes a sheet must not also press the button that was hidden under it."""
import threading

import pytest

pytestmark = pytest.mark.live
sync_api = pytest.importorskip("playwright.sync_api")


@pytest.fixture
def page(tmp_path, monkeypatch):
    from werkzeug.serving import make_server

    import arcade.app as arcade_app
    from arcade import family

    for module in (arcade_app, family):
        monkeypatch.setattr(module, "ARCADE_DIR", tmp_path)
        monkeypatch.setattr(module, "GAMES_DIR", tmp_path / "games")
    monkeypatch.setattr(family, "STATE_FILE", tmp_path / "family.json")
    family.sync()
    for game in ("good-word", "jubilee"):
        family.set_state(f"family-{game}", "published")
    server = make_server("127.0.0.1", 0, arcade_app.app, threaded=True)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    with sync_api.sync_playwright() as pw:
        try:
            browser = pw.chromium.launch()
        except sync_api.Error:
            try:
                browser = pw.chromium.launch(channel="chrome")
            except sync_api.Error:
                pytest.skip("no browser here")
        context = browser.new_context(viewport={"width": 360, "height": 780}, is_mobile=True, has_touch=True)
        yield context.new_page(), f"http://127.0.0.1:{server.server_port}"
        browser.close()
    server.shutdown()


def test_closing_a_sheet_presses_nothing_underneath(page):
    page, base = page
    page.goto(f"{base}/play/family-good-word?home=1")
    game = page.frame_locator("iframe")
    game.locator("#gw-name").fill("Annabelle")
    game.locator("#gw-host").tap()
    game.locator("#gw-menu").tap()
    # Whatever the game draws there next: leaving put "New game" under the finger, and started one.
    page.frames[-1].evaluate("""() => { const b = document.createElement('button');
      b.id = 'under'; b.style.cssText = 'position:fixed;inset:0;z-index:50;opacity:0';
      b.onclick = () => { window.pressed = (window.pressed || 0) + 1; }; document.body.appendChild(b); }""")
    game.locator(".fk-sheet .fk-btn").first.tap()
    page.wait_for_timeout(600)
    assert game.locator(".fk-sheet").count() == 0
    assert page.frames[-1].evaluate("window.pressed || 0") == 0
    game.locator("#under").tap()
    assert page.frames[-1].evaluate("window.pressed || 0") == 1  # the next tap counts as ever


def test_a_swipe_presses_nothing_in_jubilee(page):
    """Its buttons acted at the first touch: swiping through the pieces chose the one under the finger."""
    page, base = page
    asked = []
    page.on("request", lambda r: asked.append(r.post_data or "") if r.url.endswith("/api/jubilee/rooms") and r.method == "POST" else None)
    page.goto(f"{base}/play/family-jubilee?home=1")
    game = page.frame_locator("iframe")
    pieces = game.locator("#jb-tokens .jb-token")
    pieces.nth(2).wait_for()
    chosen = "() => [...document.querySelectorAll('#jb-tokens .jb-token')].findIndex((t) => t.classList.contains('on'))"
    frame = page.frames[-1]
    before = frame.evaluate(chosen)
    assert before >= 0
    box = pieces.nth(3).bounding_box()
    x, y = box["x"] + 20, box["y"] + 20
    finger = page.context.new_cdp_session(page)
    finger.send("Input.dispatchTouchEvent", {"type": "touchStart", "touchPoints": [{"x": x, "y": y}]})
    for step in range(1, 8):
        finger.send("Input.dispatchTouchEvent", {"type": "touchMove", "touchPoints": [{"x": x - 15 * step, "y": y}]})
    finger.send("Input.dispatchTouchEvent", {"type": "touchEnd", "touchPoints": []})
    page.wait_for_timeout(300)
    assert frame.evaluate(chosen) == before
    pieces.nth(2).scroll_into_view_if_needed()
    pieces.nth(2).tap()
    page.wait_for_timeout(200)
    assert frame.evaluate(chosen) == 2
    # The screen is drawn anew while the finger is down: the tap still counts.
    pieces.nth(1).scroll_into_view_if_needed()
    box = pieces.nth(1).bounding_box()
    at = [{"x": box["x"] + 20, "y": box["y"] + 20}]
    finger.send("Input.dispatchTouchEvent", {"type": "touchStart", "touchPoints": at})
    frame.evaluate("() => { const row = document.getElementById('jb-tokens'); row.innerHTML = row.innerHTML; }")
    finger.send("Input.dispatchTouchEvent", {"type": "touchEnd", "touchPoints": []})
    page.wait_for_timeout(300)
    assert frame.evaluate(chosen) == 1
    # Enter in the code box joins, as before.
    game.locator("#jb-name").fill("Ann")
    game.locator("#jb-code-in").fill("QQQQ")
    game.locator("#jb-code-in").press("Enter")
    page.wait_for_timeout(700)
    assert any("QQQQ" in body for body in asked)
