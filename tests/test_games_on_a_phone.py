"""The family games as games on a phone of their own: no TV, on the home screen, one way in, Pause that holds."""
from __future__ import annotations

import re
import shutil
import subprocess
import threading
import xml.dom.minidom
from pathlib import Path

import pytest

pytest.importorskip("flask", reason="flask required for arcade.app imports")

import arcade.app as arcade_app
from arcade import family

SOURCE = Path(family.SOURCE_DIR)
GAMES = [p.name for p in sorted(SOURCE.iterdir()) if (p / "game.html").is_file()]


@pytest.fixture
def client(tmp_path, monkeypatch):
    for module in (family, arcade_app):
        monkeypatch.setattr(module, "ARCADE_DIR", tmp_path)
        monkeypatch.setattr(module, "GAMES_DIR", tmp_path / "games")
    monkeypatch.setattr(family, "STATE_FILE", tmp_path / "family.json")
    family.sync()
    for name in GAMES:
        family.set_state(f"family-{name}", "published")
    return arcade_app.app.test_client()


@pytest.mark.parametrize("name", GAMES)
def test_every_game_goes_on_the_home_screen_and_opens_full_screen(client, name):
    page = f"/play/family-{name}"
    assert f'<link rel="manifest" href="{page}/app.webmanifest">' in client.get(page).get_data(as_text=True)
    app = client.get(f"{page}/app.webmanifest").get_json()
    assert app["display"] == "fullscreen" and app["start_url"] == page and app["name"]
    icon = client.get(app["icons"][0]["src"])
    assert icon.mimetype == "image/svg+xml"
    xml.dom.minidom.parseString(icon.get_data())
    assert "<text" not in icon.get_data(as_text=True), "drawn, not the phone's own emoji"


def test_only_a_family_game_has_a_home_screen_app(client):
    assert client.get("/play/no-such-game/app.webmanifest").status_code == 404
    assert client.get("/play/no-such-game/icon.svg").status_code == 404


def test_parable_party_does_not_ask_for_a_tv():
    page = (SOURCE / "good-word" / "game.html").read_text(encoding="utf-8")
    start = page[page.index("function viewJoin()"):page.index("function howToCard()")]
    assert "TV" not in start
    lobby = page[page.index("function viewLobby("):page.index("function clockLeft()")]
    assert lobby.index('id="gw-start"') < lobby.index('id="gw-tv-open"'), "playing comes before the TV"


def test_no_rule_names_keys_a_phone_does_not_have():
    for name in GAMES:
        rules = re.search(r"howTo: \[(.*?)\n    \]", (SOURCE / name / "game.html").read_text(encoding="utf-8"), re.S)
        for line in (rules.group(1).splitlines() if rules else []):
            if line.startswith('      ["') and re.search(r"arrow keys|space (?:bar|jumps)", line, re.I):
                assert "pointer: coarse" in line, f"{name}: {line.strip()}"


@pytest.mark.live
def test_checkers_pause_holds_and_end_ends_it(client):
    from playwright.sync_api import sync_playwright
    from werkzeug.serving import make_server

    server = make_server("127.0.0.1", 0, arcade_app.app, threaded=True)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        with sync_playwright() as pw:
            browser = pw.chromium.launch(channel="chrome")
            page = browser.new_context(viewport={"width": 360, "height": 700}, has_touch=True, is_mobile=True).new_page()
            page.goto(f"http://127.0.0.1:{server.server_port}/play/family-checkers")
            game = page.frames[-1]
            game.wait_for_selector('[data-fk="go"]')
            game.tap('[data-fk="go"]')
            game.tap('[data-level="easy"]')  # one question, how strong, and the game begins
            game.wait_for_function("window.__checkers.status === 'playing' && window.__familyKit.state === 'playing'")
            game.tap('[data-fk="pause"]')
            page.wait_for_timeout(2600)  # longer than two updates from the server
            assert game.evaluate("window.__familyKit.state") == "paused"
            game.tap('[data-fk="quit"]')
            page.wait_for_timeout(2600)
            assert game.evaluate("[window.__familyKit.state, window.__checkers.code]") == ["title", None]
            browser.close()
    finally:
        server.shutdown()


def test_all_games_are_on_one_phone_page_and_lead_back_to_it(client):
    page = client.get("/games").get_data(as_text=True)
    assert re.findall(r'href="/play/family-([a-z-]+)\?home=1"', page) and set(re.findall(r'href="/play/family-([a-z-]+)\?home=1"', page)) == set(GAMES)
    assert "home=1" in client.get(f"/play/family-{GAMES[0]}?home=1").get_data(as_text=True)
    app = client.get("/games/app.webmanifest").get_json()
    assert app["start_url"] == "/games" and app["scope"] == "/"
    assert client.get("/games/icon.svg").mimetype == "image/svg+xml"
    family.set_state(f"family-{GAMES[0]}", "testing")
    assert f"family-{GAMES[0]}?" not in client.get("/games").get_data(as_text=True)


def test_one_box_takes_the_code_of_every_game(client, monkeypatch):
    monkeypatch.setattr(arcade_app, "_TV_LIMITS", {})
    from arcade import checkers, party, tv_games

    code = checkers.create_room(name="Ann", initials="AN", device_id="a1")["room"]["code"]
    assert client.get(f"/api/games/by-code/{code.lower()}").get_json()["url"] == f"/join/checkers/{code}"
    waiting, _tv_key = party.presence.open_table(tv_games.GAMES["jubilee"].slug, party.ROOM_WORDS)
    assert client.get(f"/api/games/by-code/{waiting}").get_json()["url"] == f"/join/jubilee/{waiting}"
    assert client.get("/api/games/by-code/QQQQ").status_code == 404
    checkers._rooms.pop(code, None)
    assert [client.get("/api/games/by-code/QQQQ").status_code for _ in range(20)][-1] == 429, "no guessing"


def test_the_android_app_is_offered_only_where_it_helps(client, monkeypatch):
    monkeypatch.delenv("FAMILY_GAMES_APK_URL", raising=False)
    phone, app = "Mozilla/5.0 (Linux; Android 14) Chrome/130 Mobile", "Mozilla/5.0 (Linux; Android 14) Chrome/130 FamilyGamesApp/3"
    page = lambda agent: client.get("/games", headers={"User-Agent": agent}).get_data(as_text=True)  # noqa: E731
    assert "Get the Android app" not in page(phone), "no address, no offer"
    monkeypatch.setenv("FAMILY_GAMES_APK_URL", "https://example.org/games.apk")
    assert 'href="https://example.org/games.apk"' in page(phone)
    assert "Get the Android app" not in page(app) and "Get the Android app" not in page("Mozilla/5.0 (iPhone)")


def test_invitations_open_in_the_app_once_its_key_is_known(client, monkeypatch):
    monkeypatch.delenv("FAMILY_GAMES_APP_CERT", raising=False)
    assert client.get("/.well-known/assetlinks.json").get_json() == []
    monkeypatch.setenv("FAMILY_GAMES_APP_CERT", ":".join(["ab"] * 32))
    assert client.get("/.well-known/assetlinks.json").get_json()[0]["target"]["package_name"] == "com.jarvis.familygames"


def test_jubilees_own_start_page_leads_back_to_all_games_too():
    """Jubilee hides the kit's buttons, so it once had no way back but the phone's own."""
    page = family.build_html("jubilee")
    assert 'id="jb-exit" aria-label="All games" hidden' in page
    assert "$('jb-exit').hidden = !kit.exit;" in page and "kit.exit(); }" in page
    assert "exit: canLeave ? exitGame : null," in page


def test_leaving_and_ending_a_party_are_behind_one_small_button():
    """They used to sit under every single screen, where the thumb that answers is."""
    page = (SOURCE / "good-word" / "game.html").read_text(encoding="utf-8")
    assert 'menuButton.id = "gw-menu"' in page and "roomFooter" not in page
    menu = page[page.index("function openMenu()"):page.index("render + bind")]
    # Alone there is nobody to leave behind; with others only the host ends it for all, and never at one tap.
    assert "humansOf(r).length <= 1" in menu and "r.you_are_host" in menu and "dataset.sure" in menu
    assert "stream_delay" in menu


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node")
@pytest.mark.parametrize("name", GAMES)
def test_every_script_of_a_game_can_be_read_by_a_browser(name, tmp_path):
    """One word a browser does not know (TypeScript, a stray bracket) and the whole game stays blank."""
    scripts = re.findall(r"<script(?![^>]*\bsrc=)([^>]*)>(.*?)</script>", family.build_html(name), re.S)
    assert scripts
    for number, (kind, script) in enumerate(scripts):
        if "json" in kind:
            continue
        file = tmp_path / f"{number}.{'mjs' if 'module' in kind else 'js'}"
        file.write_text(script, encoding="utf-8")
        checked = subprocess.run(["node", "--check", str(file)], capture_output=True, text=True, timeout=30)
        assert checked.returncode == 0, checked.stderr[:600]


@pytest.fixture
def phone_page(client):
    """A page in a hidden browser, on a server of its own."""
    from werkzeug.serving import make_server

    sync_api = pytest.importorskip("playwright.sync_api")
    server = make_server("127.0.0.1", 0, arcade_app.app, threaded=True)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    with sync_api.sync_playwright() as pw:
        try:
            browser = pw.chromium.launch()
        except sync_api.Error:
            try:
                browser = pw.chromium.launch(channel="chrome")
            except sync_api.Error:
                server.shutdown()
                pytest.skip("no browser here")

        def start(game: str, width: int, height: int, start: str = "[data-fk=go]", room: str = ""):
            page = browser.new_context(viewport={"width": width, "height": height}, is_mobile=True, has_touch=True).new_page()
            page.goto(f"http://127.0.0.1:{server.server_port}/game/family-{game}/index.html?embed=1{room and '&room=' + room}")
            if start:
                page.tap(start)
            return page

        yield start
        browser.close()
    server.shutdown()


@pytest.mark.parametrize(("width", "height"), [(320, 568), (360, 740), (780, 360)])
def test_a_garden_fills_the_phone_and_can_always_be_watered(phone_page, width, height):
    page = phone_page("garden-pipes", width, height)
    page.wait_for_function("window.__pipes && window.__pipes.board()")
    found = page.evaluate("""() => {
      const P = window.__pipes, a = P.area(), l = P.limits(), b = P.board();
      let bad = 0;
      for (let level = 1; level <= 8; level++) for (let i = 0; i < 6; i++) {
        const g = P.generate(level, l.maxCols, l.maxRows, l.landscape);
        if (!P.allWatered(g, P.flow(g, true)) || P.allWatered(g, P.flow(g, false))) bad++;
      }
      return { long: Math.max(b.L.W / a.w, b.L.H / a.h), fits: b.L.W <= a.w + 1 && b.L.H <= a.h + 1, cell: P.cellSize(), bad };
    }""")
    assert found["long"] >= 0.72 and found["fits"], found
    assert found["cell"] >= 44, "a finger hits a pipe"
    assert found["bad"] == 0


def test_a_round_of_memory_meadow_is_won_by_tapping_and_leads_to_the_next(phone_page):
    page = phone_page("memory-meadow", 360, 740)
    page.wait_for_function("window.__meadow && window.__meadow.phase === 'play'")
    page.wait_for_timeout(900)
    faces: dict[str, list[dict]] = {}
    for card in page.evaluate("window.__meadow.cards()"):
        faces.setdefault(card["face"], []).append(card)
    for pair in faces.values():
        for card in pair:
            page.touchscreen.tap(card["x"], card["y"])
            page.wait_for_timeout(450)
        page.wait_for_timeout(800)
    page.wait_for_function("window.__meadow.level === 2", timeout=15000)


def _hop(page, path):
    """Taps a move square by square, where the page draws them."""
    for square in path:
        x, y = page.evaluate("(s) => (({ x, y }) => [x, y])(window.__checkers.squareCenter(s))", square)
        page.touchscreen.tap(x, y)
        page.wait_for_timeout(120)


def test_two_people_play_checkers_on_one_phone(phone_page, client):
    page = phone_page("checkers", 360, 740, start='text="Two on this phone"')
    errors: list[str] = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.wait_for_function("window.__checkers.status === 'playing'")
    code = page.evaluate("window.__checkers.code")
    turns, taken = [], 0
    for _ in range(40):
        room = page.evaluate("(({ status, turn, legal, history }) => ({ status, turn, legal, history }))(window.__checkers)")
        if taken or room["status"] != "playing":
            break
        turns.append(room["turn"])
        move = next((m for m in room["legal"] if m["captures"]), room["legal"][len(turns) % len(room["legal"])])
        _hop(page, move["path"])
        page.wait_for_function("(n) => window.__checkers.history > n || window.__checkers.status !== 'playing'", arg=room["history"])
        page.wait_for_timeout(700)  # the piece has landed, what it took has flown away
        taken = len(move["captures"])
    assert turns == ["red", "black"] * (len(turns) // 2) + ["red"] * (len(turns) % 2) and len(turns) > 1
    assert taken, "somebody took a piece"
    assert errors == []
    # Nobody else gets into it, by its code or by chance.
    assert client.post("/api/checkers/rooms", json={"code": code, "name": "Stranger", "device_id": "other"}).status_code in (403, 409)
    other = client.post("/api/checkers/rooms", json={"mode": "quick", "name": "Stranger", "device_id": "other"}).get_json()
    assert other["room"]["code"] != code


@pytest.mark.parametrize(("asked", "played"), [("easy", "easy"), ("medium", "medium"), ("strong", "strong"), ("hard", "medium"), (None, "medium"), (["easy"], "medium")])
def test_the_computer_is_as_strong_as_asked(client, asked, played):
    room = client.post("/api/checkers/rooms", json={"mode": "ai", "name": "Anna", "ai_level": asked}).get_json()["room"]
    assert room["ai_level"] == played
    assert room["players"]["black"]["name"] == "Computer"


@pytest.mark.parametrize(("width", "height"), [(320, 568), (740, 360)])
def test_an_invitation_to_checkers_fits_the_phone(phone_page, width: int, height: int) -> None:
    """Held sideways, "Send the invitation" used to lie below the edge."""
    page = phone_page("checkers", width, height, start='text="Invite a friend"')
    page.wait_for_selector('[data-ck="copy"]')
    page.wait_for_timeout(300)
    for what in ("code", "copy", "ai", "tv", "cancel"):
        box = page.eval_on_selector(f'[data-ck="{what}"]', "n => { const b = n.getBoundingClientRect(); return [b.top, b.bottom, innerHeight]; }")
        assert box[0] >= 0 and box[1] <= box[2], (what, box)


@pytest.mark.parametrize(("width", "height"), [(320, 568), (360, 740), (740, 360)])
@pytest.mark.parametrize(("game", "rooms", "host", "name", "join", "own", "new"), [
    ("jubilee", "/api/jubilee/rooms", {"name": "Annabelle", "token": "ark"}, "#jb-name", "#jb-join", "#jb-own", "#jb-create"),
    ("good-word", "/api/party/rooms", {"name": "Annabelle"}, "#gw-name", "#gw-join", "#gw-own", "#gw-host"),
])
def test_who_scans_the_code_on_the_tv_gets_one_big_button_to_join(phone_page, client, game, rooms, host, name, join, own, new, width, height):
    """"New game" used to be the big button and "Join" lay below the edge of a small phone."""
    code = client.post(rooms, json=host).get_json()["room"]["code"]
    page = phone_page(game, width, height, start="", room=code)
    page.wait_for_selector(join, state="visible")
    page.wait_for_timeout(600)
    assert not page.is_visible(new), "one way in"
    box = page.eval_on_selector(join, "n => { const b = n.getBoundingClientRect(); return [b.top, b.bottom, innerHeight, b.width / innerWidth]; }")
    assert box[0] >= 0 and box[1] <= box[2] and box[3] > (0.4 if width > height else 0.7), box
    page.tap(own)
    assert page.is_visible(new) and not page.is_visible(own), "a game of their own is one tap away"
    page.reload()
    page.fill(name, "Ben")
    page.tap(join)
    page.wait_for_function("name => document.body.innerText.includes(name)", arg="Annabelle")
    assert "Ben" in [p["name"] for p in client.get(f"{rooms}/{code}").get_json()["room"]["players"]]
