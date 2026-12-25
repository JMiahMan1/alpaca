"""One thing at a time: the dice, the walk, the card, and only then what it brought."""
import re
from pathlib import Path

from arcade import family, jubilee

ROOT = Path(__file__).resolve().parents[1]
STATIC = ROOT / "arcade" / "static"
TV = (ROOT / "arcade" / "templates" / "jubilee_tv.html").read_text(encoding="utf-8")


def _room(place=0, roll=None, card=None):
    return {"players": [{"position": place}], "last_roll": roll, "last_card": card}


def test_nobody_is_asked_before_the_piece_has_arrived():
    room = _room()
    jubilee._walk_at(room, 100.0)
    room["players"][0]["position"] = 7
    room["last_roll"] = {"n": 1, "d1": 3, "d2": 4}
    walk = jubilee._walk_at(room, 200.0)
    assert walk == 200.0 + jubilee.WALK_LEAD_SECONDS
    assert room["act_at"] >= walk + 7 * jubilee.HOP_SECONDS - 0.001
    # Asking again does not move the moment.
    assert jubilee._walk_at(room, 201.0) == walk


def test_a_drawn_card_is_read_before_the_choice():
    plain, drew = _room(), _room()
    for room in (plain, drew):
        jubilee._walk_at(room, 100.0)
        room["players"][0]["position"] = 7
        room["last_roll"] = {"n": 1, "d1": 3, "d2": 4}
    drew["last_card"] = {"n": 1, "seat": 0}
    for room in (plain, drew):
        jubilee._walk_at(room, 200.0)
    assert drew["act_at"] >= plain["act_at"] + jubilee.CARD_READ_SECONDS


def test_a_new_match_starts_without_waiting():
    room = _room(7, {"n": 4, "d1": 3, "d2": 4})
    jubilee._walk_at(room, 100.0)
    room["players"][0]["position"], room["last_roll"] = 0, None
    jubilee._walk_at(room, 200.0)
    assert room["act_at"] == 200.0


def test_the_tv_and_the_phone_throw_the_same_drawn_dice():
    for n in range(1, 7):
        assert (STATIC / "dice" / f"die-{n}.webp").stat().st_size > 5000
    assert '<script src="/static/dice.js"></script>' in TV
    page = family.build_html("jubilee")
    assert "window.FamilyDice = {" in page
    assert "FamilyDice.show(host, d1, d2" in page


def test_the_middle_of_the_board_shows_one_scene_at_a_time():
    for scene in ("land", "card"):
        for part in ("cNow", "cDice", "cEventSlot"):
            assert f".tvCenter[data-scene={scene}] .{part}" in TV
    moments = TV[TV.index("function bigMoments(room)"):TV.index("function poll()")]
    assert "endLand();\n      showDice(r, true);" in moments


def test_every_sign_an_old_tv_cannot_draw_has_its_picture():
    pictures = {p.stem for p in (STATIC / "twemoji").glob("*.svg")}
    missing = set()
    for name in ("jubilee_tv.html", "checkers_tv.html", "party_tv.html", "tv_home.html"):
        page = (ROOT / "arcade" / "templates" / name).read_text(encoding="utf-8")
        for sign in re.findall("[\U0001F900-\U0001FAFF]", page):
            if f"{ord(sign):x}" not in pictures:
                missing.add(sign)
    assert not missing


def test_tv_pages_keep_their_spacing_on_old_tvs():
    """LG's 2020 browser ignores ``gap`` in a flex box: neighbours would touch."""
    for name in ("jubilee_tv.html", "checkers_tv.html", "party_tv.html", "tv_home.html"):
        page = (ROOT / "arcade" / "templates" / name).read_text(encoding="utf-8")
        assert not re.findall(r"display: (?:inline-)?flex;[^}]*[ ;]gap:", page), name
