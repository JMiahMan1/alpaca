"""TV home page tests for webOS.

Tests the /tv-home route in arcade.app with no room, one room, two rooms
and an ended room, using a real browser with the own_service marker.
"""

from __future__ import annotations

import threading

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


def test_tv_home_with_party_room(page, arcade_server):
    """With one active Parable Party room, the room code should appear."""
    from arcade import party

    result = party.create_or_join_room(name="test-player", initials="TP")
    code = result["room"]["code"]
    try:
        page.goto(arcade_server + "/tv-home")
        page.wait_for_selector("#room-list li")
        codes = page.locator("#room-list li").all_inner_texts()
        code_clean = "".join(c for c in code if c.isalnum()).upper()[:8]
        found = any(code_clean in c for c in codes)
        assert found, f"Expected room code {code_clean} in {codes}"
    finally:
        try:
            party.end_room(code, admin=True)
        except Exception:
            pass


def test_tv_home_with_jubilee_room(page, arcade_server):
    """With one active Jubilee room, the room code should appear."""
    result = jubilee.create_room({"name": "test-player", "initials": "TP", "token": "ark"})
    code = result["room"]["code"]
    try:
        page.goto(arcade_server + "/tv-home")
        page.wait_for_selector("#room-list li")
        codes = page.locator("#room-list li").all_inner_texts()
        assert code in codes or any(code in c for c in codes), f"Expected {code} in {codes}"
    finally:
        jubilee._clear_rooms()


def test_tv_home_multiple_rooms(page, arcade_server):
    """With multiple active rooms, a list should be shown."""
    from arcade import party

    party_code = party.create_or_join_room(name="p1", initials="P1")
    jubilee_result = jubilee.create_room({"name": "j1", "initials": "J1", "token": "ark"})
    jubilee_code = jubilee_result["room"]["code"]
    try:
        page.goto(arcade_server + "/tv-home")
        page.wait_for_selector("#room-list li")
        lis = page.locator("#room-list li")
        assert lis.count() >= 2, f"Expected at least 2 rooms, got {lis.count()}"
    finally:
        try:
            party.end_room(party_code, admin=True)
        except Exception:
            pass
        jubilee._clear_rooms()


def test_tv_home_ended_room(page, arcade_server):
    """With an ended room, the waiting screen should return."""
    from arcade import party

    result = party.create_or_join_room(name="test-player", initials="TP")
    code = result["room"]["code"]
    try:
        page.goto(arcade_server + "/tv-home")
        page.wait_for_selector("#room-list li")

        # End the room
        party.end_room(code, admin=True)

        # Refresh and check waiting screen returns
        page.reload()
        page.wait_for_selector("#waiting")
        assert page.locator("#waiting").is_visible()
        assert page.locator("#game").is_hidden()
    finally:
        try:
            party.end_room(code, admin=True)
        except Exception:
            pass
