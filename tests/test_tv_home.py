"""TV home page tests for webOS.

Tests the /tv-home route in arcade.app with no room, one room, two rooms
and an ended room, using a real browser with the own_service marker.
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import subprocess
import tarfile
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


def test_tv_home_idle_shows_scan_code(page, arcade_server):
    """Idle waiting screen shows a scannable join code/QR, never a stuck 'unknown'."""
    page.goto(arcade_server + "/tv-home")
    # The QR box appears with a resolvable join target (the arcade's own address).
    page.wait_for_selector("#join-qr:not([hidden])")
    assert page.locator("#join-code").is_hidden(), "'Code: unknown' must not stay when a join URL exists"
    src = page.locator("#join-qr-img").get_attribute("src") or ""
    assert "join.svg" in src, f"Expected the join QR image, got {src!r}"
    url_text = page.locator("#join-url").inner_text().strip()
    assert url_text and url_text != "unknown", f"Expected a readable join URL, got {url_text!r}"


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


# ---- IPK build tests ----


def _run_build():
    repo_root = Path(__file__).resolve().parent.parent
    ipk_path = repo_root / "data" / "family-games.ipk"
    result = subprocess.run(
        ["python3", "scripts/build_webos_app.py", "http://localhost:5001/tv-home"],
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
        member_data = data[offset + 60:offset + 60 + size]
        members[name] = member_data
        member_end = offset + 60 + size
        if member_end % 2:
            member_end += 1
        offset = member_end
    return members


def test_ipk_unpacked_and_checked():
    """The built .ipk can be unpacked and contains the expected files."""
    ipk_path = _run_build()
    members = _parse_ipk(ipk_path)
    assert "debian-binary" in members
    assert "control.tar.gz" in members
    assert "data.tar.gz" in members

    # Check data.tar.gz contents
    data_tar = members["data.tar.gz"]
    with tarfile.open(fileobj=io.BytesIO(data_tar), mode="r:gz") as tf:
        names = {m.name for m in tf.getmembers()}
        assert "debian-binary" in names
        assert "opt/alt/web/family-games/index.html" in names
        assert "opt/alt/web/family-games/appinfo.json" in names
        assert "opt/alt/web/family-games/icons/icon.xpm" in names

        # Check appinfo.json
        appinfo_data = tf.extractfile("opt/alt/web/family-games/appinfo.json").read()
        appinfo = json.loads(appinfo_data)
        assert appinfo["type"] == "web"
        assert appinfo["handleRelaunch"] is True
        assert appinfo["disableBackHistoryAPI"] is True
        assert appinfo["resolution"] == "1920x1080"


def test_ipk_deterministic():
    """Building twice from the same input yields byte-identical output."""
    repo_root = Path(__file__).resolve().parent.parent
    ipk_path = repo_root / "data" / "family-games.ipk"

    _run_build()
    with open(ipk_path, "rb") as f:
        hash1 = hashlib.md5(f.read()).hexdigest()

    _run_build()
    with open(ipk_path, "rb") as f:
        hash2 = hashlib.md5(f.read()).hexdigest()

    assert hash1 == hash2, f"Build not deterministic: {hash1} != {hash2}"
