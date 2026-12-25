"""Finished matches are kept, a guest is the same person next time, and nobody else hears about it."""

import json

import pytest

from arcade import app as arcade_app
from arcade import checkers, jubilee, party, results

GRANDMA, ANNA, STRANGER = "phone-grandma-0001", "phone-anna-0002", "phone-stranger-3"


def player(name, phone="", score=0, won=False, computer=False):
    return {"name": name, "device_id": phone, "score": score, "won": won, "computer": computer}


def play(match, *players, game="checkers"):
    results.record(game, match, list(players))
    results.flush()


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(arcade_app, "ADMIN_TOKEN", "for-jarvis")
    return arcade_app.app.test_client()


def test_a_guest_is_the_same_person_in_every_game_and_under_a_new_name():
    play("A", player("Grandma", GRANDMA, 9, True), player("Anna", ANNA, 4))
    play("B", player("Granny", GRANDMA, 1500), player("Anna", ANNA, 2100, True), game="jubilee")
    board = {p["name"]: p for p in results.scores(everybody=True)["people"]}
    assert set(board) == {"Granny", "Anna"}
    assert (board["Granny"]["games"], board["Granny"]["wins"]) == (2, 1)
    assert board["Granny"]["by_game"]["checkers"] == {"games": 1, "wins": 1, "best": 9}
    assert board["Anna"]["by_game"]["jubilee"]["best"] == 2100


def test_a_match_handed_in_twice_counts_once():
    for _ in range(2):
        play("A", player("Grandma", GRANDMA, 9, True), player("Anna", ANNA, 4))
    assert len(results.scores(everybody=True)["results"]) == 1


def test_the_computer_and_a_shared_phone_are_nobody_on_the_scoreboard():
    play("A", player("Computer", score=12, won=True, computer=True), player("Anna", ANNA, 3))
    play("B", player("Red", GRANDMA, 5, True), player("Black", GRANDMA, 2))
    out = results.scores(everybody=True)
    assert [(p["name"], p["wins"]) for p in out["people"]] == [("Anna", 0)]
    assert [p["name"] for p in out["results"][1]["players"]] == ["Computer", "Anna"]


def test_the_winner_stands_first_and_equal_scores_share_a_place():
    play("A", player("Loses rich", ANNA, 900), player("Wins", GRANDMA, 100, True), player("Also", "x1", 900))
    assert [(p["name"], p["place"]) for p in results.scores(everybody=True)["results"][0]["players"]] == [
        ("Wins", 1), ("Loses rich", 2), ("Also", 2)]


def test_a_phone_hears_only_about_its_own_matches(client):
    play("A", player("Grandma", GRANDMA, 9, True), player("Anna", ANNA, 4))
    play("B", player("Secret", "other-phone", 9, True), player("Anna", ANNA, 1))

    def ask(**headers):
        return client.get("/api/family/scores", headers=headers).get_json()

    assert ask()["results"] == ask(**{"X-Device-Id": STRANGER})["results"] == []
    assert ask(**{"X-Arcade-Token": "wrong"})["people"] == []
    hers = ask(**{"X-Device-Id": GRANDMA})
    assert "Secret" not in json.dumps(hers) and len(hers["results"]) == 1
    # Anna's other match is not hinted at either.
    assert {p["name"]: (p["games"], p["you"]) for p in hers["people"]} == {"Grandma": (1, True), "Anna": (1, False)}
    everything = ask(**{"X-Arcade-Token": "for-jarvis"})
    assert len(everything["results"]) == 2
    assert GRANDMA not in json.dumps(everything)  # the id is what proves who asks


def test_only_jarvis_renames_somebody_or_joins_an_old_and_a_new_phone(client):
    play("A", player("Gran", GRANDMA, 9, True), player("Anna", ANNA, 4))
    play("B", player("Gran (new phone)", "phone-new", 9, True), player("Anna", ANNA, 4))
    ids = {p["name"]: p["id"] for p in results.scores(everybody=True)["people"]}
    new, old, jarvis = ids["Gran (new phone)"], ids["Gran"], {"X-Arcade-Token": "for-jarvis"}
    assert client.post(f"/api/family/people/{new}", json={"name": "X"}).status_code == 401
    assert client.post(f"/api/family/people/{new}", json={"same_as": new}, headers=jarvis).status_code == 400
    assert client.post("/api/family/people/999", json={"name": "X"}, headers=jarvis).status_code == 404
    assert client.post(f"/api/family/people/{new}", json={"same_as": old}, headers=jarvis).status_code == 200
    assert client.post(f"/api/family/people/{old}", json={"name": "Grandma", "kind": "family"}, headers=jarvis).status_code == 200
    # Joining them the other way round as well must not lose the person.
    assert client.post(f"/api/family/people/{old}", json={"same_as": new}, headers=jarvis).status_code == 400
    top = results.scores(everybody=True)["people"][0]
    assert (top["name"], top["kind"], top["wins"]) == ("Grandma", "family", 2)
    assert len(results.scores("phone-new")["results"]) == 2  # the new phone knows the old games


def test_a_finished_checkers_match_is_kept_and_its_rematch_too():
    made = checkers.create_room(mode="friend", name="Grandma", device_id=GRANDMA)
    code, one = made["room"]["code"], made["player_id"]
    checkers.join_room(code, name="Anna", device_id=ANNA)
    room = checkers._rooms[code]
    checkers._finish(room, checkers.RED, "no-piece-moves")
    checkers.reset_room(code, one)
    checkers._finish(room, checkers.BLACK, "no-piece-moves")
    results.flush()
    out = results.scores(GRANDMA)
    assert len(out["results"]) == 2 and {p["wins"] for p in out["people"]} == {1}


def test_a_finished_jubilee_match_is_kept():
    made = jubilee.create_room({"name": "Grandma", "device_id": GRANDMA})
    code = made["room"]["code"]
    jubilee.join_room(code, {"name": "Anna", "device_id": ANNA})
    room = jubilee._rooms[code]
    room["players"][1]["bankrupt"] = True
    assert jubilee._maybe_finish(room) and jubilee._maybe_finish(room)
    results.flush()
    out = results.scores(ANNA)
    assert [(p["name"], p["won"]) for p in out["results"][0]["players"]] == [("Grandma", True), ("Anna", False)]


def test_a_finished_parable_party_match_is_kept_and_no_phone_id_is_given_out():
    out = party.create_or_join_room(code="SCORE", player_id="p1", name="Grandma", create_if_missing=True, device_id=GRANDMA)
    party.create_or_join_room(code="SCORE", player_id="p2", name="Anna", device_id=ANNA)
    room = party._rooms["SCORE"]
    assert GRANDMA not in json.dumps(out) + json.dumps(party.serialize_room(room, viewer_id="p2"))
    room["players"]["p2"]["score"] = 700
    room.update(phase="reveal", round=party.TOTAL_ROUNDS, total_rounds=party.TOTAL_ROUNDS)
    party._advance_unlocked(room)
    results.flush()
    kept = results.scores(GRANDMA)["results"]
    assert room["phase"] == "finished" and kept[0]["players"][0]["name"] == "Anna" and kept[0]["players"][0]["won"]


def test_a_full_disk_does_not_end_the_game(monkeypatch, capsys):
    monkeypatch.setattr(results, "_write", lambda job: (_ for _ in ()).throw(OSError("disk full")))
    play("A", player("Anna", ANNA, 1, True))
    monkeypatch.undo()
    assert "not kept" in capsys.readouterr().out
    play("B", player("Anna", ANNA, 1, True))
    assert len(results.scores(ANNA)["results"]) == 1
