"""A stranger on the internet cannot look around in the family's games; a guest with a code can play."""
import pytest

import arcade.app as arcade_app
from arcade import checkers, jubilee, party, visitors

HOME = {"X-Real-IP": "192.168.7.20"}
OUTSIDE = {"X-Real-IP": "203.0.113.9"}
LISTS = ("/api/rooms/live", "/api/tv-home/rooms", "/api/party/rooms", "/api/jubilee/rooms", "/api/checkers/rooms")


@pytest.fixture
def client():
    visitors.forget()
    yield arcade_app.app.test_client()
    visitors.forget()
    jubilee._clear_rooms()


def _room(client):
    made = client.post("/api/jubilee/rooms", json={"name": "Hannah"}, headers=HOME).get_json()
    return made["room"]["code"]


@pytest.mark.parametrize("path", LISTS)
def test_a_stranger_sees_no_running_game_and_no_name(client, path):
    code = _room(client)
    told = client.get(path, headers=OUTSIDE)
    assert told.get_json()["rooms"] == []
    assert code not in told.text and "Hannah" not in told.text


def test_at_home_the_running_games_are_listed(client):
    code = _room(client)
    for headers in (HOME, {}, {"X-Forwarded-For": "198.51.100.4, 10.0.0.8"}):
        assert [r["code"] for r in client.get("/api/tv-home/rooms", headers=headers).get_json()["rooms"]] == [code]


def test_a_tv_outside_finds_the_room_of_its_own_code(client):
    code = _room(client)
    assert [r["code"] for r in client.get(f"/api/tv-home/rooms?code={code}", headers=OUTSIDE).get_json()["rooms"]] == [code]


def test_a_visitor_cannot_claim_to_be_at_home(client):
    _room(client)
    # The proxy in the house adds the address it saw; whatever stood there before is the visitor's own claim.
    for headers in ({"X-Forwarded-For": "192.168.7.20, 203.0.113.9"}, {"X-Real-IP": "203.0.113.9", "X-Forwarded-For": "192.168.7.20"}):
        assert client.get("/api/rooms/live", headers=headers).get_json()["rooms"] == []
    # Straight from the internet, without a proxy: headers count for nothing.
    told = client.get("/api/rooms/live", headers=HOME, environ_overrides={"REMOTE_ADDR": "203.0.113.9"})
    assert told.get_json()["rooms"] == []


def test_guessing_codes_locks_a_visitor_out(client):
    code = _room(client)
    for n in range(visitors.WRONG_CODES):
        assert client.get(f"/api/jubilee/rooms/NOPE{n}", headers=OUTSIDE).status_code == 404
    for path in (f"/api/jubilee/rooms/{code}", f"/api/games/by-code/{code}", f"/api/tv-home/tables/{code}"):
        assert client.get(path, headers=OUTSIDE).status_code == 429
    assert client.post("/api/jubilee/rooms", json={"code": code, "name": "Eve"}, headers=OUTSIDE).status_code == 429
    # Somebody else, and everybody at home, plays on.
    assert client.get(f"/api/jubilee/rooms/{code}", headers={"X-Real-IP": "203.0.113.77"}).status_code == 200
    assert client.get(f"/api/jubilee/rooms/{code}", headers=HOME).status_code == 200


def test_wrong_codes_in_joining_count_too(client):
    for n in range(visitors.WRONG_CODES):
        assert client.post("/api/checkers/rooms", json={"code": f"NOPE{n}", "name": "Eve"}, headers=OUTSIDE).status_code == 404
    assert client.post("/api/checkers/rooms", json={"code": "NOPE", "name": "Eve"}, headers=OUTSIDE).status_code == 429


def test_a_phone_that_keeps_asking_for_an_ended_room_is_not_locked_out(client):
    for _ in range(visitors.WRONG_CODES * 3):
        assert client.get("/api/jubilee/rooms/GONE22", headers=OUTSIDE).status_code == 404


def test_nobody_at_home_is_ever_locked_out(client):
    for n in range(visitors.WRONG_CODES * 2):
        assert client.get(f"/api/jubilee/rooms/NOPE{n}", headers=HOME).status_code == 404


def test_a_guest_with_the_code_joins_from_anywhere(client):
    code = _room(client)
    joined = client.post("/api/jubilee/rooms", json={"code": code, "name": "Guest"}, headers=OUTSIDE)
    assert joined.status_code == 200 and len(joined.get_json()["room"]["players"]) == 2


def test_quick_match_never_seats_a_stranger_with_the_family(client):
    with checkers._lock:
        checkers._rooms.clear()
    assert client.post("/api/checkers/rooms", json={"mode": "quick", "name": "Hannah"}, headers=HOME).status_code == 200
    told = client.post("/api/checkers/rooms", json={"mode": "quick", "name": "Eve"}, headers=OUTSIDE)
    assert told.status_code == 403 and "Hannah" not in told.text


def test_there_are_thousands_of_codes_and_each_is_easy_to_type():
    assert len(set(party.ROOM_WORDS)) == len(party.ROOM_WORDS) > 100
    assert all(len(w) == 4 and w.isalpha() for w in party.ROOM_WORDS)


def test_the_server_starts_the_way_the_container_starts_it():
    """The container runs app.py from inside its folder, where every module is imported by its bare name."""
    import os
    import subprocess
    import sys
    from pathlib import Path

    folder = Path(arcade_app.__file__).parent
    code = "import app; assert app.visitors.__name__ == 'visitors'; print('ok')"
    out = subprocess.run([sys.executable, "-c", code], cwd=folder,
                         env={**os.environ, "PYTHONPATH": os.pathsep.join([str(folder.parent), os.environ.get("PYTHONPATH", "")])}, capture_output=True, text=True, timeout=60)
    assert out.stdout.strip().endswith("ok"), out.stderr[-600:]
