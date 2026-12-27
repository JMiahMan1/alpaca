"""Shared multiplayer presence for the arcade's room games.

Every room game (Jubilee!, Checkers, Parable Party) has the same two
questions: is a person still at this seat, and is a TV showing the stage? This
module answers both the same way for every game, so the phones of any game can
switch to "hand" mode while a TV shows the board, and back when it goes away.

A stage (the TV page) calls :func:`mark_stage` each time it polls; a phone asks
:func:`stage_connected`. Rooms are plain dicts owned by each game's module and
already guarded by that module's lock.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import secrets
import threading
import time
from collections.abc import Callable, Iterable
from typing import Any

#: A TV that has not polled for this long is gone (it polls about once a second).
STAGE_PRESENCE_SECONDS = 8.0
#: A player who has not polled for this long has left the table.
PLAYER_PRESENCE_SECONDS = 45.0


def mark_stage(room: dict[str, Any], now: float | None = None) -> None:
    """Record that a TV stage is showing ``room`` right now."""
    room["stage_seen_at"] = time.time() if now is None else now


def stage_connected(room: dict[str, Any], now: float | None = None) -> bool:
    """Whether a TV stage showed ``room`` within the last few seconds."""
    seen = float(room.get("stage_seen_at") or 0)
    current = time.time() if now is None else now
    return seen > 0 and current - seen < STAGE_PRESENCE_SECONDS


def player_present(player: dict[str, Any] | None, now: float | None = None,
                   window: float = PLAYER_PRESENCE_SECONDS) -> bool:
    """Whether a person (never the computer) still polls this seat."""
    if not player or player.get("is_ai"):
        return False
    current = time.time() if now is None else now
    return current - float(player.get("last_seen") or 0) < window


# --- Back to your own seat ------------------------------------------------------
#
# Everybody comes back to a game that has begun: by their private player id (a reload), by this
# browser's marker (its storage was cleared), or from another phone by picking their name. Picking a
# name works only for a seat that nobody has polled for TAKE_BACK_SECONDS: nobody can take the seat of
# someone who is connected, and a locked screen between two turns does not give a seat away. Someone who
# sits at this table already cannot take a second seat. A seat that moves gets a new private id, so
# the phone it left can no longer play it (:func:`has_moved`): one seat, one phone.

#: How long a phone must have been silent before another one may take its seat.
TAKE_BACK_SECONDS = 90.0


class SeatsTaken(ValueError):
    """The game has begun. ``away`` lists the people whose seat waits for them."""

    def __init__(self, message: str, seats: dict[Any, dict[str, Any] | None], now: float | None = None) -> None:
        super().__init__(message)
        self.away = [{"seat": str(key), "name": str(p.get("name") or "Player"), "token": p.get("token") or p.get("avatar")}
                     for key, p in seats.items() if p and _waits(p, now, TAKE_BACK_SECONDS)]


def _waits(player: dict[str, Any], now: float | None, window: float) -> bool:
    return (not player.get("is_ai") and not player.get("is_bot") and not player.get("bankrupt")
            and not player.get("spectator") and not player_present(player, now, window))


def seat_of(room: dict[str, Any], seats: dict[Any, dict[str, Any] | None], *, player_id: Any = None,
            device_id: str = "", take_seat: Any = None, begun: bool = True, now: float | None = None) -> Any:
    """The key in ``seats`` of the seat this person holds, or takes back now; None when there is none.
    A seat that moves gets its new private id here: read it from the player afterwards."""
    humans = {key: p for key, p in seats.items() if p and not p.get("is_ai") and not p.get("is_bot")}
    for key, p in humans.items():
        if player_id and p.get("id") == player_id:
            return key
    if not begun:
        return None
    same_phone = [key for key, p in humans.items() if device_id and p.get("device_id") == device_id]
    for key in same_phone:
        if _waits(humans[key], now, PLAYER_PRESENCE_SECONDS):
            move_seat(room, humans[key], secrets.token_hex(16))
            return key
    if same_phone or take_seat is None:
        return None
    for key, p in humans.items():
        if str(key) == str(take_seat) and _waits(p, now, TAKE_BACK_SECONDS):
            move_seat(room, p, secrets.token_hex(16))
            if device_id:
                p["device_id"] = device_id
            return key
    return None


def move_seat(room: dict[str, Any], player: dict[str, Any], new_id: str) -> None:
    """Give a player a new private id everywhere in the room. The screens keep knowing them as before."""
    old = str(player["id"])
    first = room.get("known_as", {}).get(old, old)
    moved = [*room.get("moved", []), old]
    names = dict(room.pop("known_as", {}))
    room.pop("moved", None)
    _rename(room, old, new_id)
    names.pop(old, None)
    names[new_id] = first
    room["known_as"], room["moved"] = names, moved


def _rename(value: Any, old: str, new: str) -> Any:
    if isinstance(value, dict):
        items = [(new if k == old else k, _rename(v, old, new)) for k, v in value.items()]
        value.clear()
        value.update(items)
        return value
    if isinstance(value, list):
        value[:] = [_rename(v, old, new) for v in value]
        return value
    if isinstance(value, (tuple, set)):
        return type(value)(_rename(v, old, new) for v in value)
    return new if isinstance(value, str) and value == old else value


def known_as(room: dict[str, Any], player_id: str) -> str:
    """The first private id of this seat: what its public stand-in is made from."""
    return room.get("known_as", {}).get(player_id, player_id)


def has_moved(room: dict[str, Any], player_id: Any) -> bool:
    """Whether the phone that asks lost its seat to another phone."""
    return bool(player_id) and player_id in room.get("moved", ())


# --- Several games at once -------------------------------------------------
#
# Jubilee!, Parable Party and Checkers each keep their own rooms, and any
# number of each can run at the same time. Two things are shared between them:
#
# * Room codes. Every game draws friendly words from the same list, so one
#   game could pick NOAH while another already had it: two different games
#   under one code in the family's "playing now" list and in conversation.
#   Each game registers its rooms here and every picker avoids all of them.
# * TVs. A screen shows one room at a time. When a room ends it takes its
#   stage off the TV it was cast to -- but only if that TV still shows it, so
#   a Parable Party ending never blanks the Jubilee game cast there since.

_code_sources: list[Callable[[], Iterable[str]]] = []
_screen_lock = threading.Lock()
_screen_owner: dict[str, tuple[str, str]] = {}


def register_rooms(source: Callable[[], Iterable[str]]) -> None:
    """Add a game's live room codes (a callable returning them) to the shared pool."""
    if source not in _code_sources:
        _code_sources.append(source)


def codes_in_use() -> set[str]:
    """Every room code any game is using now."""
    codes: set[str] = set()
    for source in list(_code_sources):
        try:
            codes.update(str(c).upper() for c in tuple(source()))
        except Exception:
            continue
    return codes


#: A code picked but not yet in its game's rooms is held this long.
_RESERVE_SECONDS = 30.0
_code_lock = threading.Lock()
_reserved: dict[str, float] = {}


def reserve_code(code: str, now: float | None = None) -> bool:
    """Hold ``code`` for a new room if no game uses or holds it; True when it is
    now ours. Picking and holding happen under one lock, so two games opening
    rooms at the same instant never both take the same word."""
    clean = str(code).upper()
    current = time.time() if now is None else now
    with _code_lock:
        in_use = codes_in_use()
        for held, at in list(_reserved.items()):
            # Expired, or now a real room (which codes_in_use covers anyway).
            if current - at > _RESERVE_SECONDS or held in in_use:
                del _reserved[held]
        if clean in _reserved or clean in in_use:
            return False
        _reserved[clean] = current
        return True


def pick_code(words: Iterable[str], alphabet: str, fallback_prefix: str) -> str:
    """A free room code for any game: a friendly word and two digits (NOAH47), else a random
    four-character code, held for the caller (see :func:`reserve_code`). The words are no secret,
    so the digits and the lock-out in ``visitors`` keep strangers from guessing a room."""
    import secrets

    random = secrets.SystemRandom()
    pool = [f"{word}{a}{b}" for word in words for a in "2345679" for b in "2345679"]  # 0, 1 and 8 look like O, I and B
    random.shuffle(pool)
    for candidate in pool:
        if reserve_code(candidate):
            return candidate
    for _ in range(200):
        candidate = "".join(random.choices(alphabet, k=4))
        if reserve_code(candidate):
            return candidate
    while True:
        candidate = f"{fallback_prefix}{random.randint(100, 9999)}"
        if reserve_code(candidate):
            return candidate


# --- Told at once -------------------------------------------------------------
#
# The TV and the phones each looked once a second, on their own clocks, so a move
# reached the screens up to a second or two apart. Now a screen asks
# ``/changes?since=<rev>`` and is answered the moment the room differs.

_change = threading.Condition()
_revisions: dict[tuple[str, str], str] = {}
#: Each waiting screen holds a thread; the server is on the public internet.
MAX_WAITING = 80
_waiting = 0


def _what_shows(value: Any) -> Any:
    """A room without the marks of who looked when: those change with every look."""
    if isinstance(value, dict):
        return {str(k): _what_shows(v) for k, v in value.items()
                if not str(k).endswith(("last_seen", "seen_at", "updated_at")) and k != "secret"}
    if isinstance(value, (list, tuple)):
        return [_what_shows(v) for v in value]
    return value if isinstance(value, (str, int, float, bool, type(None))) else str(type(value))


def note_change(game: str, code: str, room: dict[str, Any] | None) -> str:
    """Compare a room with what the screens know and wake them if it differs. Call it with the
    game's lock held. Changes that come by time (a phase ending, the computer's move) happen in
    somebody's look at the room, so whoever looks first tells everybody."""
    key = (game, str(code).upper())
    rev = hashlib.md5(json.dumps(_what_shows(room), sort_keys=True).encode(), usedforsecurity=False).hexdigest()[:12] if room else "gone"
    with _change:
        if _revisions.get(key) != rev:
            _revisions[key] = rev
            if len(_revisions) > 500:
                for old in list(_revisions)[:250]:
                    del _revisions[old]
            _change.notify_all()
    return rev


def wait_for_change(game: str, code: str, since: str, seconds: float) -> str:
    """The room's revision, as soon as it is not ``since`` (or after ``seconds``)."""
    global _waiting
    key = (game, str(code).upper())
    with _change:
        if _waiting >= MAX_WAITING:
            return ""
        _waiting += 1
        try:
            _change.wait_for(lambda: _revisions.get(key, since) != since, timeout=seconds)
            return _revisions.get(key, since)
        finally:
            _waiting -= 1


#: A TV that opened a table asks after it every two seconds; silent this long, it has left.
TABLE_SECONDS = 120.0
_table_lock = threading.Lock()
_tables: dict[str, dict[str, Any]] = {}


def open_table(game: str, words: Iterable[str]) -> tuple[str, str]:
    """A room code for ``game`` that a TV shows before anybody is in the room.

    There is no room yet: the first phone that joins with the code opens it and is its host
    (:func:`take_table`), so a TV nobody plays on never leaves an empty room behind.

    Returns ``(code, tv_key)``: the room code shown on screen, and a random TV key that only
    the TV that opened the table (or a "Show on a TV" link) receives. The TV key authorises
    ending the game from the TV.
    """
    code = pick_code(words, "ABCDEFGHJKLMNPQRSTUVWXYZ23456789", "TV")
    tv_key = secrets.token_hex(16)
    with _table_lock:
        _tables[code] = {"game": game, "seen_at": time.time(), "tv_key": tv_key}
    return code, tv_key


def table_game(code: str, *, seen: bool = False) -> str | None:
    """Which game waits under ``code``, or None. ``seen``: the TV asks, so the table stays."""
    clean, now = str(code).upper(), time.time()
    with _table_lock:
        for held in [c for c, t in _tables.items() if now - t["seen_at"] > TABLE_SECONDS]:
            del _tables[held]
        table = _tables.get(clean)
        if table is not None and seen:
            table["seen_at"] = now
        return table["game"] if table else None


def take_table(code: str, game: str) -> str | None:
    """The first phone sits down: returns the table's TV key once, and only for the game the
    table was opened for. Returns None when there is no such table."""
    if table_game(code) != game:
        return None
    with _table_lock:
        entry = _tables.pop(str(code).upper(), None)
        return entry.get("tv_key") if entry else None


register_rooms(lambda: tuple(_tables))


def _reset_for_tests() -> None:
    with _code_lock:
        _reserved.clear()
    with _table_lock:
        _tables.clear()
    with _screen_lock:
        _screen_owner.clear()


def claim_screen(screen_id: str, game: str, code: str) -> None:
    """``game``'s room ``code`` is on ``screen_id`` now (whatever showed there before is not)."""
    if screen_id:
        with _screen_lock:
            _screen_owner[screen_id] = (game, str(code).upper())


def release_screen(screen_id: str, game: str, code: str) -> bool:
    """Forget the screen if this room still owns it; True when it did (so take it off)."""
    if not screen_id:
        return False
    with _screen_lock:
        if _screen_owner.get(screen_id) == (game, str(code).upper()):
            del _screen_owner[screen_id]
            return True
        return False


def free_screen(room: dict[str, Any] | None, game: str, show: Callable[..., Any]) -> None:
    """Take a closed room off its TV, unless another game (or room) was put there since.

    ``show`` is party's :func:`show_stage_on_screen`. It is a network call, so it runs on its own thread."""
    screen = (room or {}).get("cast_screen")
    if not screen:
        return
    code = room["code"]  # type: ignore[index]
    if not release_screen(screen, game, code) and screen_owner(screen) is not None:
        return
    slug = {} if game == "party" else {"game": f"family-{game}"}
    threading.Thread(target=lambda: show(screen, "", room_code=code, stop=True, **slug),
                     name=f"{game}-release-{code}", daemon=True).start()


def screen_owner(screen_id: str) -> tuple[str, str] | None:
    with _screen_lock:
        return _screen_owner.get(screen_id)


# --- Rooms survive a restart ------------------------------------------------
#
# Rooms live in memory, so every deploy (a container restart) ended every game
# in progress: the TV fell to "game over" and phones lost their seats. The app
# saves each game's rooms to disk every couple of seconds (only when they
# changed, written to a temporary file and swapped in, so a crash mid-write
# never leaves half a file) and loads them back when it starts.

ROOM_SAVE_SECONDS = 2.0


def _rooms_file(directory: str, game: str) -> str:
    import os
    return os.path.join(directory, f"rooms-{game}.json")


def restore_rooms(directory: str, game: str, rooms: dict[str, Any], lock: Any) -> int:
    """Load a game's saved rooms into ``rooms``; returns how many came back."""
    import json
    import os
    path = _rooms_file(directory, game)
    if not os.path.exists(path):
        return 0
    try:
        with open(path, encoding="utf-8") as fh:
            saved = json.load(fh)
    except (OSError, ValueError):
        return 0
    if not isinstance(saved, dict):
        return 0
    with lock:
        for code, room in saved.items():
            if isinstance(room, dict) and code not in rooms:
                rooms[code] = room
    return len(saved)


def save_rooms_once(directory: str, game: str, rooms: dict[str, Any], lock: Any, last: dict[str, str]) -> bool:
    """Write the rooms if they changed since the last write; True when written."""
    import json
    import os
    with lock:
        data = json.dumps(rooms, separators=(",", ":"), sort_keys=True)
    if last.get(game) == data:
        return False
    os.makedirs(directory, exist_ok=True)
    path = _rooms_file(directory, game)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        fh.write(data)
    os.replace(tmp, path)
    last[game] = data
    return True


def start_room_saver(directory: str, games: dict[str, tuple[dict[str, Any], Any]]) -> threading.Thread:
    """Save every game's rooms in the background (``games``: name -> (rooms, lock))."""
    last: dict[str, str] = {}

    def run() -> None:
        while True:
            for game, (rooms, lock) in games.items():
                with contextlib.suppress(Exception):   # a full disk must not stop the games
                    save_rooms_once(directory, game, rooms, lock, last)
            time.sleep(ROOM_SAVE_SECONDS)

    t = threading.Thread(target=run, name="room-saver", daemon=True)
    t.start()
    return t
