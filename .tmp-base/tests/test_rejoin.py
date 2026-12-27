"""A game that has begun: closed to newcomers, open to its own people, from any phone."""
from __future__ import annotations

import pytest

import arcade.app as arcade_app
from arcade import checkers, jubilee, party, presence


@pytest.fixture
def client():
    arcade_app.app.config["TESTING"] = True
    with arcade_app.app.test_client() as c:
        yield c
    jubilee._clear_rooms()
    checkers._rooms.clear()
    party._rooms.clear()


def _jubilee(client):
    ann = client.post("/api/jubilee/rooms", json={"name": "Ann", "device_id": "a"}).get_json()
    code = ann["room"]["code"]
    ben = client.post("/api/jubilee/rooms", json={"code": code, "name": "Ben", "device_id": "b"}).get_json()
    client.post(f"/api/jubilee/rooms/{code}/start", json={"player_id": ann["player_id"]})
    seats = {str(i): p for i, p in enumerate(jubilee._rooms[code]["players"])}
    return "/api/jubilee/rooms", code, ann["player_id"], ben["player_id"], seats


def _checkers(client):
    ann = client.post("/api/checkers/rooms", json={"name": "Ann", "device_id": "a"}).get_json()
    code = ann["room"]["code"]
    ben = client.post("/api/checkers/rooms", json={"code": code, "name": "Ben", "device_id": "b"}).get_json()
    return "/api/checkers/rooms", code, ann["player_id"], ben["player_id"], checkers._rooms[code]["seats"]


def _party(client):
    client.post("/api/party/rooms", json={"code": "ZION", "name": "Ann", "player_id": "ann-id"})
    client.post("/api/party/rooms", json={"code": "ZION", "name": "Ben", "player_id": "ben-id"})
    room = party._rooms["ZION"]
    room["phase"] = "writing"
    room["players"]["ben-id"]["score"] = 700
    room["submissions"]["ben-id"] = {"player_id": "ben-id", "text": "manna"}
    return "/api/party/rooms", "ZION", "ann-id", "ben-id", {party.public_id(room, i): p for i, p in room["players"].items()}


GAMES = pytest.mark.parametrize("begin", [_jubilee, _checkers, _party])
ONE_PHONE = pytest.mark.parametrize("begin", [_jubilee, _checkers])  # Parable Party's phones keep their own id


def _look(client, url, code, pid):
    return client.get(f"{url}/{code}?player_id={pid}").get_json()["room"]


def _me(room):
    return room.get("you")


def _away(seats, name):
    key, player = next((k, p) for k, p in seats.items() if p["name"] == name)
    player["last_seen"] -= presence.TAKE_BACK_SECONDS + 1
    return str(key)


@GAMES
def test_a_connected_players_seat_is_never_offered_or_given(client, begin):
    url, code, _ann, ben, seats = begin(client)
    r = client.post(url, json={"code": code, "name": "Ben", "device_id": "c"})
    assert r.status_code == 409
    assert r.get_json()["begun"] is True and r.get_json()["away"] == []
    # Asking for a seat whose person is there does not push them off it.
    taken = next(str(k) for k, p in seats.items() if p["name"] == "Ben")
    assert client.post(url, json={"code": code, "device_id": "c", "take_seat": taken}).status_code == 409
    assert _me(_look(client, url, code, ben)), "Ben still plays"


@GAMES
def test_another_phone_takes_its_persons_seat_back(client, begin):
    url, code, _ann, ben, seats = begin(client)
    seat = _away(seats, "Ben")
    refused = client.post(url, json={"code": code, "device_id": "new"}).get_json()
    assert [(p["seat"], p["name"]) for p in refused["away"]] == [(seat, "Ben")]
    assert ben not in str(refused), "a private player id is never shown"
    back = client.post(url, json={"code": code, "device_id": "new", "take_seat": seat}).get_json()
    assert back["success"] and _me(_look(client, url, code, back["player_id"]))
    # One seat, one phone: the one he left is told so and can play no more.
    old = _look(client, url, code, ben)
    assert back["player_id"] != ben and old["moved"] is True and not _me(old)
    # He is back, so the seat is not offered to the next phone.
    assert client.post(url, json={"code": code, "device_id": "c", "take_seat": seat}).status_code == 409


@GAMES
def test_a_locked_screen_does_not_give_the_seat_away(client, begin):
    url, code, _ann, _ben, seats = begin(client)
    seat, ben = next((k, p) for k, p in seats.items() if p["name"] == "Ben")
    ben["last_seen"] -= presence.TAKE_BACK_SECONDS - 10
    assert client.post(url, json={"code": code, "name": "Ben", "device_id": "c", "take_seat": str(seat)}).status_code == 409


@ONE_PHONE
def test_somebody_who_plays_cannot_take_a_second_seat(client, begin):
    url, code, _ann, _ben, seats = begin(client)
    seat = _away(seats, "Ben")
    assert client.post(url, json={"code": code, "device_id": "a", "take_seat": seat}).status_code == 409


def test_parable_party_keeps_points_and_answers_and_still_takes_late_players(client):
    url, code, _ann, _ben, seats = _party(client)
    shown = _away(seats, "Ben")
    new = client.post(url, json={"code": code, "name": "Cara", "player_id": "cara-id", "as_new": True}).get_json()
    assert new["success"] and len(party._rooms[code]["players"]) == 3
    back = client.post(url, json={"code": code, "name": "Benjamin", "player_id": "tablet", "take_seat": shown}).get_json()
    room = party._rooms[code]
    mine = room["players"][back["player_id"]]
    assert mine["score"] == 700 and mine["name"] == "Ben" and len(room["players"]) == 3
    assert room["submissions"][back["player_id"]]["text"] == "manna" and "ben-id" not in room["submissions"]
    assert back["room"]["you"] == shown, "the screens keep knowing him as the same person"


@ONE_PHONE
def test_the_same_phone_comes_back_even_with_its_storage_cleared(client, begin):
    url, code, _ann, _ben, seats = begin(client)
    _away(seats, "Ben")
    assert client.post(url, json={"code": code, "device_id": "b"}).get_json()["success"]


@GAMES
def test_a_reload_keeps_the_seat(client, begin):
    url, code, ann, _ben, _seats = begin(client)
    assert client.post(url, json={"code": code, "player_id": ann}).get_json()["player_id"] == ann
