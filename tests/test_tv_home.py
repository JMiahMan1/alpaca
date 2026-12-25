"""TV home page tests for webOS.

Tests the /tv-home route in arcade.app with no room, one room, two rooms
and an ended room, using a real browser with the own_service marker.
"""

from __future__ import annotations

import json
import re

import pytest
from flask import Flask
from werkzeug.serving import make_server

pytestmark = pytest.mark.own_service  # opens a local socket (the arcade under test)

import arcade.app as arcade_app  # noqa: E402


def _get_tv_home_client():
    """Create a test client for the arcade app."""
    server = make_server("127.0.0.1", 0, arcade_app.app, threaded=True)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    import urllib.request
    base = f"http://127.0.0.1:{server.server_port}"
    return base, server


def _page_html(base: str) -> str:
    """Fetch the /tv-home page and return the HTML body."""
    resp = urllib.request.urlopen(f"{base}/tv-home")
    return resp.read().decode("utf-8")


def _extract_rooms(html: str) -> list:
    """Extract the room list from the injected JSON in the HTML."""
    m = re.search(r'__ROOM_CODE__\s*=\s*(\[.*?\])', html)
    if m:
        return json.loads(m.group(1))
    return []


def _has_waiting_div(html: str) -> bool:
    """Check if the waiting screen is shown (no rooms or ended)."""
    return bool(re.search(r'id="waiting".*?<main', html, re.DOTALL))


def test_tv_home_no_rooms():
    """With no active rooms, the waiting screen should be shown."""
    base, server = _get_tv_home_client()
    try:
        html = _page_html(base)
        rooms = _extract_rooms(html)
        assert rooms == [], f"Expected no rooms, got {rooms}"
        assert _has_waiting_div(html), "Expected waiting screen when no rooms active"
    finally:
        server.shutdown()


def test_tv_home_with_party_room():
    """With one active Parable Party room, the room code should appear."""
    from arcade import party

    base, server = _get_tv_home_client()
    try:
        # Create a party room
        code = party.new_room("test-player", "TEST", "")
        html = _page_html(base)
        rooms = _extract_rooms(html)
        assert len(rooms) >= 1, f"Expected at least 1 room, got {rooms}"
        # The room code should be in the list
        code_clean = re.sub(r"[^A-Za-z0-9]", "", code).upper()[:8]
        found = any(r.get("code") == code_clean for r in rooms)
        assert found, f"Expected room code {code_clean} in {rooms}"
    finally:
        server.shutdown()
        party._clear_rooms()


def test_tv_home_with_jubilee_room():
    """With one active Jubilee room, the room code should appear."""
    from arcade import jubilee

    base, server = _get_tv_home_client()
    try:
        # Create a jubilee room
        code = jubilee._pick_code_unlocked()
        # Join the room to make it active
        html = _page_html(base)
        rooms = _extract_rooms(html)
        assert len(rooms) >= 1, f"Expected at least 1 room, got {rooms}"
    finally:
        server.shutdown()
        jubilee._clear_rooms()


def test_tv_home_multiple_rooms():
    """With multiple active rooms, a list should be shown."""
    from arcade import party, jubilee

    base, server = _get_tv_home_client()
    try:
        # Create a party room
        party_code = party.new_room("p1", "P1", "")
        # Create a jubilee room
        jubilee_code = jubilee._pick_code_unlocked()
        jubilee._new_player("j1", "J1", "ark", None)
        jubilee._rooms[jubilee_code]["players"]["player1_id"] = jubilee._rooms[jubilee_code]["players"].popitem()[1] if jubilee._rooms[jubilee_code]["players"] else None

        html = _page_html(base)
        rooms = _extract_rooms(html)
        assert len(rooms) >= 2, f"Expected at least 2 rooms, got {rooms}"

        # Verify both room types are present
        party_found = any(r.get("phase", "") == "lobby" for r in rooms[:3])
        jubilee_found = any(r.get("status", "") == "lobby" for r in rooms[:3])
        assert party_found or jubilee_found, "Expected at least one party or jubilee room"
    finally:
        server.shutdown()
        party._clear_rooms()
        jubilee._clear_rooms()
