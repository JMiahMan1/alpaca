"""Who won what: every finished match of Jubilee, Checkers and Parable Party.

Rooms live in memory, so without this the winner is forgotten with the room.
A finished match is one row in a small database in the arcade's data folder.

A person is recognised by the phone: every game sends the same id of its own
making (``FamilyKit.phone``), so a guest who plays Checkers today and Jubilee
next month is one person. Only a salted hash of that id is stored, and no
answer ever contains it. Somebody with a new phone can be joined to the person
they were. The computer is listed in a match but is nobody on the scoreboard,
and so is a phone that held two seats: nobody knows which of the two played.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import queue
import re
import secrets
import sqlite3
import threading
import time
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

GAMES = ("jubilee", "checkers", "party")
KINDS = ("guest", "family")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS results (
    id INTEGER PRIMARY KEY, result_key TEXT NOT NULL UNIQUE, game TEXT NOT NULL,
    ended_at REAL NOT NULL, players TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS people (
    id INTEGER PRIMARY KEY, phone TEXT NOT NULL UNIQUE, name TEXT NOT NULL, kind TEXT NOT NULL DEFAULT 'guest',
    renamed INTEGER NOT NULL DEFAULT 0, joined_to INTEGER);
"""

_path_override: str | None = None
# The games finish a match while they hold the lock of their rooms, so nothing
# here may make them wait for the disk: one thread writes, in order.
_waiting: queue.Queue[dict[str, Any]] = queue.Queue()
_writer: threading.Thread | None = None
_writer_lock = threading.Lock()


def set_db_path(path: str | None) -> None:
    """Keep the results in another file (tests); None goes back to the data folder."""
    global _path_override
    _path_override = path


@contextmanager
def _open() -> Iterator[sqlite3.Connection]:
    path = _path_override or os.path.join(os.getenv("ARCADE_DIR", "data/arcade"), "results.db")
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    db = sqlite3.connect(path, timeout=30)
    db.row_factory = sqlite3.Row
    try:
        db.executescript(_SCHEMA)
        with db:
            db.execute("INSERT OR IGNORE INTO meta VALUES ('salt', ?)", (secrets.token_hex(32),))
            yield db
    finally:
        db.close()


def _clean(phone: Any) -> str:
    return re.sub(r"[^A-Za-z0-9_-]", "", str(phone or ""))[:64]


def _hashed(db: sqlite3.Connection, phone: str) -> str:
    salt = db.execute("SELECT value FROM meta WHERE key = 'salt'").fetchone()["value"]
    return hmac.new(salt.encode(), phone.encode(), hashlib.sha256).hexdigest()


def record(game: str, match: Any, players: list[dict[str, Any]]) -> None:
    """Hand in a finished match and return at once.

    ``match`` names this one match (room, when it was opened, which match of the
    evening): handed in twice, it is written once. Each player: ``name``,
    ``score``, ``won``, ``computer`` and ``device_id``.
    """
    global _writer
    if game not in GAMES:
        raise ValueError(f"unknown game {game!r}")
    _waiting.put({"key": f"{game}:{match}", "game": game, "ended": time.time(), "players": [
        {"name": str(p.get("name") or "Player")[:40], "score": p.get("score"), "won": bool(p.get("won")),
         "computer": bool(p.get("computer")), "phone": _clean(p.get("device_id"))} for p in players]})
    with _writer_lock:
        if _writer is None or not _writer.is_alive():
            _writer = threading.Thread(target=_write_all, name="family-results", daemon=True)
            _writer.start()


def flush() -> None:
    """Wait until every match handed in is written (tests)."""
    _waiting.join()


def _write_all() -> None:
    while True:
        job = _waiting.get()
        try:
            _write(job)
        except Exception as exc:  # a full disk must not end the evening
            print(f"[results] a {job['game']} match was not kept: {exc}", flush=True)
        finally:
            _waiting.task_done()


def _write(job: dict[str, Any]) -> None:
    seats = Counter(p["phone"] for p in job["players"])
    # The winner stands first, then the score decides; the same score is the same place.
    order = sorted((p for p in job["players"]), key=lambda p: (not p["won"], -(p["score"] or 0)))
    rows: list[dict[str, Any]] = []
    for i, p in enumerate(order):
        before = order[i - 1] if i else None
        tied = before is not None and (p["won"], p["score"]) == (before["won"], before["score"])
        rows.append({"name": p["name"], "score": p["score"], "won": p["won"], "computer": p["computer"],
                     "place": rows[-1]["place"] if tied else i + 1, "person": None})
    with _open() as db:
        if db.execute("SELECT 1 FROM results WHERE result_key = ?", (job["key"],)).fetchone():
            return
        for p, row in zip(order, rows, strict=True):
            if p["computer"] or not p["phone"] or seats[p["phone"]] > 1:
                continue
            phone = _hashed(db, p["phone"])
            db.execute("INSERT INTO people (phone, name) VALUES (?, ?) ON CONFLICT (phone) DO UPDATE SET "
                       "name = CASE WHEN renamed THEN name ELSE excluded.name END", (phone, p["name"]))
            row["person"] = db.execute("SELECT id FROM people WHERE phone = ?", (phone,)).fetchone()["id"]
        db.execute("INSERT INTO results (result_key, game, ended_at, players) VALUES (?, ?, ?, ?)",
                   (job["key"], job["game"], job["ended"], json.dumps(rows)))


def scores(phones: Any = None, *, everybody: bool = False, limit: int = 20) -> dict[str, Any]:
    """The last matches and a scoreboard made from them all.

    ``phones`` (comma separated) sees the matches it played in and the people it
    played with, nothing else; ``everybody`` is for the household's own pages.
    """
    with _open() as db:
        people = {row["id"]: dict(row) for row in db.execute("SELECT * FROM people")}
        hashes = {_hashed(db, _clean(p)) for p in str(phones or "").split(",")[:8] if _clean(p)}
        matches = db.execute("SELECT game, ended_at, players FROM results ORDER BY ended_at DESC, id DESC").fetchall()

    def who(number: Any) -> int | None:
        return people[number]["joined_to"] or number if number in people else None

    mine = {who(number) for number, person in people.items() if person["phone"] in hashes}
    board: dict[int, dict[str, Any]] = {}
    last: list[dict[str, Any]] = []
    for match in matches:
        rows = json.loads(match["players"])
        for row in rows:
            row["person"] = who(row["person"])
            row["you"] = row["person"] in mine
            if row["person"] is not None:
                row["name"] = people[row["person"]]["name"]
        if not everybody and not any(row["you"] for row in rows):
            continue
        for row in rows:
            if row["person"] is None:
                continue
            person = people[row["person"]]
            entry = board.setdefault(row["person"], {
                "id": row["person"], "name": person["name"], "kind": person["kind"], "you": row["you"],
                "last_played": match["ended_at"], "games": 0, "wins": 0, "by_game": {}})
            game = entry["by_game"].setdefault(match["game"], {"games": 0, "wins": 0, "best": None})
            for count in (entry, game):
                count["games"] += 1
                count["wins"] += int(row["won"])
            if row["score"] is not None:
                game["best"] = max(row["score"], game["best"] if game["best"] is not None else row["score"])
        if len(last) < limit:
            last.append({"game": match["game"], "ended_at": match["ended_at"], "players": rows})
    ranking = sorted(board.values(), key=lambda e: (-e["wins"], -e["games"], e["name"].lower()))
    return {"results": last, "people": ranking}


def change_person(number: int, *, name: Any = None, kind: Any = None, same_as: Any = None) -> bool:
    """Give a person another name, say whether they are family or a guest, or join
    them to the person they already were on their old phone. False if there is no such person."""
    with _open() as db:
        row = db.execute("SELECT * FROM people WHERE id = ?", (number,)).fetchone()
        if row is None:
            return False
        if name is not None:
            clean = re.sub(r"\s+", " ", str(name)).strip()[:40]
            if not clean:
                raise ValueError("a person needs a name")
            db.execute("UPDATE people SET name = ?, renamed = 1 WHERE id = ?", (clean, number))
        if kind is not None:
            if kind not in KINDS:
                raise ValueError("a person is family or a guest")
            db.execute("UPDATE people SET kind = ? WHERE id = ?", (kind, number))
        if same_as is not None:
            other = db.execute("SELECT id, joined_to FROM people WHERE id = ?", (same_as,)).fetchone()
            target = (other["joined_to"] or other["id"]) if other else None
            if target is None or target == number:
                raise ValueError("choose another person")
            # Everybody who was joined to them moves along, so one step always leads to the person.
            db.execute("UPDATE people SET joined_to = ? WHERE id = ? OR joined_to = ?", (target, number, number))
        return True
