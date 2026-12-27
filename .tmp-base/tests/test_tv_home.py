"""TV home page tests for webOS.

Tests the /tv-home route in arcade.app with no room, one room, two rooms
and an ended room, using a real browser with the own_service marker.
"""

from __future__ import annotations

import contextlib
import io
import json
import subprocess
import tarfile
import tempfile
import threading
from pathlib import Path

import pytest
from playwright.sync_api import sync_playwright

pytestmark = pytest.mark.own_service  # opens a local socket (the arcade under test)

import arcade.app as arcade_app  # noqa: E402
from arcade import jubilee  # noqa: E402


@pytest.fixture
def arcade_server():
    from werkzeug.serving import make_server

    server = make_server("127.0.0.1", 0, arcade_app.app, threaded=True)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()
    jubilee._clear_rooms()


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
def page(arcade_server, browser):
    context = browser.new_context()
    pg = context.new_page()
    yield pg
    context.close()


def test_tv_home_no_rooms(page, arcade_server):
    """With no active rooms, the waiting screen should be shown."""
    page.goto(arcade_server + "/tv-home")
    page.wait_for_selector("#waiting")
    assert page.locator("#waiting").is_visible()
    assert page.locator("#game").is_hidden()


def test_tv_home_offers_the_games_and_opens_a_table_for_one(page, arcade_server, monkeypatch):
    """With no game on: a card per TV game; picking one shows the code that joins that very game."""
    from arcade import family, party

    monkeypatch.setattr(arcade_app, "_game_card", lambda _slug: {"tagline": "", "art": None})
    monkeypatch.setattr(family, "state_of", lambda _slug: "published")
    page.goto(arcade_server + "/tv-home")
    page.wait_for_selector("#games > *")
    names = page.inner_text("#games")
    for title in ("Jubilee", "Parable Party", "Checkers"):
        assert title.lower() in names.lower()
    page.keyboard.press("Enter")
    page.wait_for_selector("#table:not([hidden]) #table-qr")
    code = page.inner_text("#table-code").replace(" ", "")
    assert code[:4] in party.ROOM_WORDS and len(code) == 6
    assert code in page.get_attribute("#table-qr", "src")


def test_tv_home_with_party_room(page, arcade_server):
    """With one active Parable Party room, the page auto-opens it."""
    from arcade import party

    result = party.create_or_join_room(name="test-player", initials="TP")
    code = result["room"]["code"]
    try:
        page.goto(arcade_server + "/tv-home")
        # Auto-open navigates to the party TV page.
        page.wait_for_selector("#game")
        assert page.locator("#game").is_visible()
    finally:
        with contextlib.suppress(Exception):
            party.end_room(code, admin=True)


def test_tv_home_with_jubilee_room(page, arcade_server):
    """A single Jubilee room auto-opens with the frame on the Jubilee TV page."""
    jubilee.create_room({"name": "test-player", "initials": "TP", "token": "ark"})
    try:
        page.goto(arcade_server + "/tv-home")
        page.wait_for_selector("#game")
        assert page.locator("#game").is_visible()
        src = page.locator("#game").get_attribute("src") or ""
        assert src.startswith("/jubilee/tv/"), f"Expected /jubilee/tv/<code>, got {src!r}"
    finally:
        jubilee._clear_rooms()


def test_tv_home_second_room_keeps_game_open(page, arcade_server):
    """A second room appearing while a game is open must not hide the running game."""
    from arcade import party

    result = party.create_or_join_room(name="p1", initials="P1")
    party_code = result["room"]["code"]
    try:
        page.goto(arcade_server + "/tv-home")
        page.wait_for_selector("#game")
        assert page.locator("#game").is_visible()
        src_before = page.locator("#game").get_attribute("src") or ""

        # A second room appears; the running game stays on screen.
        jubilee.create_room({"name": "j1", "initials": "J1", "token": "ark"})
        page.wait_for_timeout(3000)  # longer than the 2 s poll
        assert page.locator("#game").is_visible(), "A second room must not hide a running game"
        src_after = page.locator("#game").get_attribute("src") or ""
        assert src_after == src_before, f"Game frame changed: {src_before!r} -> {src_after!r}"
    finally:
        with contextlib.suppress(Exception):
            party.end_room(party_code, admin=True)
        jubilee._clear_rooms()


def test_tv_home_multiple_rooms(page, arcade_server):
    """With multiple active rooms, a list should be shown."""
    from arcade import party

    party_result = party.create_or_join_room(name="p1", initials="P1")
    party_code = party_result["room"]["code"]
    jubilee.create_room({"name": "j1", "initials": "J1", "token": "ark"})
    try:
        page.goto(arcade_server + "/tv-home")
        page.wait_for_selector("#room-list li")
        lis = page.locator("#room-list li")
        assert lis.count() >= 2, f"Expected at least 2 rooms, got {lis.count()}"
    finally:
        with contextlib.suppress(Exception):
            party.end_room(party_code, admin=True)
        jubilee._clear_rooms()


def test_tv_home_ended_room(page, arcade_server):
    """With an ended room, the page returns to waiting automatically."""
    from arcade import party

    result = party.create_or_join_room(name="test-player", initials="TP")
    code = result["room"]["code"]
    try:
        page.goto(arcade_server + "/tv-home")
        # Single room auto-opens to the game page.
        page.wait_for_selector("#game")
        assert page.locator("#game").is_visible()

        # End the room - the poll should auto-return to waiting without reload.
        party.end_room(code, admin=True)

        # Wait for the waiting screen to reappear automatically.
        page.wait_for_selector("#waiting")
        assert page.locator("#waiting").is_visible()
        assert page.locator("#game").is_hidden()
    finally:
        with contextlib.suppress(Exception):
            party.end_room(code, admin=True)


def test_checkers_on_two_phones_does_not_hold_back_a_party(page, arcade_server):
    from arcade import checkers, party

    board = checkers.create_room(name="Ann", initials="AN", device_id="a1")["room"]["code"]
    checkers.join_room(board, name="Ben", initials="BE", device_id="b2")
    code = party.create_or_join_room(name="test-player", initials="TP")["room"]["code"]
    try:
        page.goto(arcade_server + "/tv-home")
        page.wait_for_selector("#game")
        assert code in page.locator("#game").get_attribute("src")
    finally:
        party.end_room(code, admin=True)
        checkers._rooms.pop(board, None)


# ---- IPK build tests ----

APP_ID = "com.alpaca.familygames"
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def _run_build(server_addr="http://localhost:5001/tv-home"):
    repo_root = Path(__file__).resolve().parent.parent
    # Its own folder: tests run side by side, and one build must not read another's file.
    out_dir = Path(tempfile.mkdtemp(prefix="tv-app-"))
    ipk_path = out_dir / "family-games.ipk"
    result = subprocess.run(
        ["python3", "scripts/build_webos_app.py", server_addr, str(out_dir)],
        cwd=repo_root,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, f"Build failed: {result.stderr}"
    assert ipk_path.exists(), "IPK file not created"
    return ipk_path


def _parse_ipk(ipk_path):
    with open(ipk_path, "rb") as f:
        data = f.read()
    assert data[:8] == b"!<arch>\n", "Not a valid ar archive"
    offset = 8
    members = {}
    while offset < len(data):
        name = data[offset:offset + 16].decode("ascii").strip()
        size = int(data[offset + 48:offset + 58].decode("ascii").strip())
        members[name] = data[offset + 60:offset + 60 + size]
        member_end = offset + 60 + size
        if member_end % 2:
            member_end += 1
        offset = member_end
    return members


def _data_members(ipk_path):
    """Parse the ar archive and return the data.tar.gz member files as a dict."""
    members = _parse_ipk(ipk_path)
    assert set(members) == {"debian-binary", "control.tar.gz", "data.tar.gz"}, sorted(members)
    with tarfile.open(fileobj=io.BytesIO(members["data.tar.gz"]), mode="r:gz") as tf:
        return {m.name: tf.extractfile(m).read() for m in tf.getmembers() if m.isfile()}


def test_ipk_unpacked_and_checked():
    """The built .ipk unpacks to the usr/palm layout with valid PNGs and appinfo."""
    ipk_path = _run_build()
    files = _data_members(ipk_path)

    # Every path: the app directory and the package metadata, nothing under opt/.
    expected = {
        f"usr/palm/applications/{APP_ID}/appinfo.json",
        f"usr/palm/applications/{APP_ID}/index.html",
        f"usr/palm/applications/{APP_ID}/icon.png",
        f"usr/palm/applications/{APP_ID}/largeIcon.png",
        f"usr/palm/packages/{APP_ID}/packageinfo.json",
    }
    assert set(files) == expected, sorted(files)
    assert not any(name.startswith("opt/") for name in files), "nothing belongs under opt/"

    page = files[f"usr/palm/applications/{APP_ID}/index.html"].decode()
    assert 'var SERVER = "http://localhost:5001";' in page, "the server's address, not that of its TV page"

    # The icons are real PNGs of the right sizes (80x80 and 130x130).
    from PIL import Image
    for name, size in ((f"usr/palm/applications/{APP_ID}/icon.png", 80),
                       (f"usr/palm/applications/{APP_ID}/largeIcon.png", 130)):
        blob = files[name]
        assert blob[:8] == PNG_MAGIC, f"{name} is not a PNG"
        img = Image.open(io.BytesIO(blob))
        assert img.size == (size, size), f"{name} is {img.size}, expected {size}x{size}"

    # appinfo.json: type web, resolution, relaunch, version and vendor.
    appinfo = json.loads(files[f"usr/palm/applications/{APP_ID}/appinfo.json"])
    assert appinfo["type"] == "web"
    assert appinfo["main"] == "index.html"
    assert appinfo["handlesRelaunch"] is True, "the key is handlesRelaunch"
    assert appinfo["disableBackHistoryAPI"] is True
    assert appinfo["resolution"] == "1920x1080"
    assert appinfo["version"] == "1.1.1"
    assert appinfo["vendor"]
    assert appinfo["icon"] == "icon.png"
    assert appinfo["largeIcon"] == "largeIcon.png"

    # packageinfo.json mirrors the app id and version.
    packageinfo = json.loads(files[f"usr/palm/packages/{APP_ID}/packageinfo.json"])
    assert packageinfo["app"] == APP_ID
    assert packageinfo["id"] == APP_ID
    assert packageinfo["loc_name"] == appinfo["title"]
    assert packageinfo["package_type"] == "app"
    assert packageinfo["version"] == "1.1.1"

    # control: Architecture all, same version as appinfo.
    control_members = _parse_ipk(ipk_path)
    with tarfile.open(fileobj=io.BytesIO(control_members["control.tar.gz"]), mode="r:gz") as tf:
        control = tf.extractfile("control").read().decode("utf-8")
    assert "Architecture: all" in control
    assert "Version: 1.1.1" in control


def test_ipk_has_what_a_tv_insists_on():
    """Tried on webOS 5.6: each of these alone makes the TV answer "ipk verified failed"."""
    data = _run_build().read_bytes()
    offset = 8
    while offset < len(data):
        header = data[offset:offset + 60]
        size = int(header[48:58])
        assert header[40:48].strip() == b"100644", "the file type is part of the mode"
        body = data[offset + 60:offset + 60 + size]
        if header.startswith((b"control.tar.gz", b"data.tar.gz")):
            with tarfile.open(fileobj=io.BytesIO(body), mode="r:gz") as tf:
                assert all(member.mtime > 0 for member in tf.getmembers()), "a file from 1970"
        offset += 60 + size + size % 2


def test_ipk_deterministic():
    """Building twice from the same input yields byte-identical output."""
    assert _run_build().read_bytes() == _run_build().read_bytes()


def test_built_app_opens_tv_home_and_recovers(page, arcade_server, tmp_path):
    """The built index.html puts /tv-home in its frame, and recovers after the server was away."""
    ipk_path = _run_build(arcade_server)
    files = _data_members(ipk_path)
    index_path = tmp_path / "index.html"
    index_path.write_bytes(files[f"usr/palm/applications/{APP_ID}/index.html"])

    # The server is away at first: the probe picture is refused.
    page.route("**/api/tv-home/join.svg", lambda route: route.abort())
    page.goto(index_path.as_uri())
    page.wait_for_selector(".try-again:not([hidden])")
    assert "Cannot reach server." in page.locator("#message").inner_text()

    # The server comes back: "Try again" re-probes and the frame opens /tv-home.
    page.unroute("**/api/tv-home/join.svg")
    page.locator("#retry").click()
    page.wait_for_selector("#tvframe:not([hidden])")
    src = page.locator("#tvframe").get_attribute("src") or ""
    assert src == arcade_server + "/tv-home", f"Expected /tv-home in the frame, got {src!r}"


def test_the_app_opens_the_page_it_was_launched_with(page, arcade_server, tmp_path):
    """A game's page from the launch parameters is shown as it is; any other server's page is not."""
    index_path = tmp_path / "index.html"
    index_path.write_bytes(_data_members(_run_build(arcade_server))[f"usr/palm/applications/{APP_ID}/index.html"])
    game = arcade_server + "/tv/ZION?big=1"
    page.add_init_script("window.webOSSystem = {launchParams: " + json.dumps(json.dumps({"contentTarget": game})) + "}")
    page.goto(index_path.as_uri())
    page.wait_for_selector("#tvframe:not([hidden])")
    frame = page.locator("#tvframe")
    assert frame.get_attribute("src") == game

    # Back leads from the game to the TV home page.
    page.evaluate("document.dispatchEvent(Object.assign(new Event('keydown'), {keyCode: 461}))")
    page.wait_for_function("document.getElementById('tvframe').src.endsWith('/tv-home')")

    # The app is opened again with foreign addresses: nothing changes.
    for foreign in ("http://example.com/tv/ZION", "javascript://" + arcade_server.split("://")[1] + "/%0aalert(1)"):
        page.evaluate(
            "(url) => window.dispatchEvent(new CustomEvent('webOSRelaunch', {detail: {contentTarget: url}}))", foreign)
        page.wait_for_timeout(300)
        assert frame.get_attribute("src") == arcade_server + "/tv-home"
    page.evaluate("(url) => window.dispatchEvent(new CustomEvent('webOSRelaunch', {detail: {contentTarget: url}}))", game)
    page.wait_for_function("(url) => document.getElementById('tvframe').src === url", arg=game)
