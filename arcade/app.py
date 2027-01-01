#!/usr/bin/env python3
"""Alpaca Arcade - public scoreboard web service for top-rated benchmark games.

Standalone Flask service (own port, default 5001). Each published game is a
fully self-contained directory under data/arcade/games/<slug>/:

    game.html    frozen playable HTML artifact (served same-origin so
                 the arcade page can read the game's localStorage for
                 score auto-capture); code-kind games (pygame/desktop apps)
                 freeze game.py + screenshot.png instead, served with a
                 code viewer and download
    meta.json    title, test id/label, model, kind (playable/code), benchmark
                 validation breakdown, publish date, play count
    scores.json  persistent server-side top-5 scoreboard
    ratings.json player 1-5 star votes

Because everything lives under data/arcade, a published game survives
deletion of its benchmark data and model in Alpaca. It stays until it is
explicitly removed (DELETE /api/admin/games/<slug> with ARCADE_ADMIN_TOKEN,
or the Unpublish button in the Alpaca dashboard).
"""

import contextlib
import fcntl
import hashlib
import io
import json
import logging
import os
import re
import shlex
import threading
import time
import urllib.parse
import urllib.request
from pathlib import Path

from flask import Flask, Response, abort, jsonify, redirect, render_template, request, send_file

try:  # container runs `python arcade/app.py` (script dir on sys.path)
    import checkers
    import family
    import jubilee
    import party
    import party_music
    import results
    import tv_games
    import visitors
    from achievements import HIGH_ROLLER_SCORE, NIGHT_OWL_END, NIGHT_OWL_START, evaluate, unlocked_ids
    from curation import is_curated, load_curated
    from mobile import assess_html, prepare_playable_html
except ImportError:  # tests import `arcade.app` as a package from the repo root
    from arcade import checkers, family, jubilee, party, party_music, results, tv_games, visitors
    from arcade.achievements import HIGH_ROLLER_SCORE, NIGHT_OWL_END, NIGHT_OWL_START, evaluate, unlocked_ids
    from arcade.curation import is_curated, load_curated
    from arcade.mobile import assess_html, prepare_playable_html

ARCADE_DIR = Path(os.getenv("ARCADE_DIR", "data/arcade"))
GAMES_DIR = ARCADE_DIR / "games"
ADMIN_TOKEN = os.getenv("ARCADE_ADMIN_TOKEN", "")
PORT = int(os.getenv("ARCADE_PORT", "5001"))
MAX_SCORES = 5
# Alpaca web backend, which owns the UI sandbox (Xvfb + x11vnc + noVNC).
# Reachable as a compose service name in production; override for local dev.
WEB_BASE = os.getenv("ARCADE_WEB_URL", "http://alpaca-web:5000").rstrip("/")

SLUG_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,127}$")

app = Flask(__name__, template_folder="templates", static_folder="static")
_lock = threading.Lock()

# Household-local notification state (toggleable encouraging notifications for
# games / high scores, family multiplayer nudges, family game play-time schedule).
NOTIFICATIONS_FILE = ARCADE_DIR / "notifications.json"
NOTIFICATIONS_LOG = ARCADE_DIR / "notifications.jsonl"
NOTIFICATION_EVENT_LIMIT = 50


def _default_notification_prefs() -> dict:
    return {
        "enabled": True,
        "game_toast": True,
        "high_score_toast": True,
        "multiplayer_encourage": True,
        "schedule": {"enabled": False, "time": "18:30"},
        "games": {},
    }


def _notification_prefs() -> dict:
    data = _read_json(NOTIFICATIONS_FILE, None)
    prefs = _default_notification_prefs()
    if isinstance(data, dict):
        for key in ("enabled", "game_toast", "high_score_toast", "multiplayer_encourage"):
            if isinstance(data.get(key), bool):
                prefs[key] = data[key]
        schedule = data.get("schedule")
        if isinstance(schedule, dict):
            if isinstance(schedule.get("enabled"), bool):
                prefs["schedule"]["enabled"] = schedule["enabled"]
            if isinstance(schedule.get("time"), str):
                prefs["schedule"]["time"] = schedule["time"]
        games = data.get("games")
        if isinstance(games, dict):
            prefs["games"] = {str(k): v for k, v in games.items() if isinstance(v, (bool, dict))}
    return prefs


def _save_notification_prefs(prefs: dict) -> dict:
    clean = _default_notification_prefs()
    for key in ("enabled", "game_toast", "high_score_toast", "multiplayer_encourage"):
        if isinstance(prefs.get(key), bool):
            clean[key] = prefs[key]
    schedule = prefs.get("schedule")
    if isinstance(schedule, dict):
        clean["schedule"] = {
            "enabled": bool(schedule.get("enabled", False)),
            "time": str(schedule.get("time") or "18:30")[:5],
        }
    games = prefs.get("games")
    clean["games"] = {}
    if isinstance(games, dict):
        clean["games"] = {str(k): v for k, v in games.items() if isinstance(v, (bool, dict))}
    _write_json(NOTIFICATIONS_FILE, clean)
    return clean


def _notification_game_enabled(prefs: dict, slug: str) -> bool:
    """Per-game mute switch, layered over the household toggles."""
    if not prefs.get("enabled"):
        return False
    gate = "multiplayer_encourage" if _collection_of(slug) == "family" else "game_toast"
    if not prefs.get(gate):
        return False
    games = prefs.get("games")
    entry = games.get(slug) if isinstance(games, dict) else None
    if isinstance(entry, dict):
        return bool(entry.get("enabled", True))
    if isinstance(entry, bool):
        return entry
    return True


def _maybe_family_game_time(prefs: dict | None = None, now: str | None = None) -> dict | None:
    """The household's scheduled family-game nudge, if the clock has reached it.

    ``prefs`` defaults to the stored prefs; ``now`` is the ``HH:MM`` local stamp
    the schedule was set with, so tests (and midnight rollovers) can pin it.
    """
    prefs = _notification_prefs() if prefs is None else prefs
    schedule = prefs.get("schedule") if isinstance(prefs, dict) else None
    if not isinstance(schedule, dict) or not bool(schedule.get("enabled")):
        return None
    current = str(now if now is not None else time.strftime("%H:%M"))
    if str(schedule.get("time") or "") != current:
        return None
    event_id = f"family-game-time:{time.strftime('%Y-%m-%dT%H:%M')}"
    # One nudge per scheduled minute: every events poll re-checks the window.
    if any(e.get("id") == event_id for e in _notification_events(NOTIFICATION_EVENT_LIMIT)):
        return None
    event = {
        "id": event_id,
        "game": "",
        "kind": "family_game_time",
        "title": "🎲 Family game time!",
        "body": "The family game window is open - grab a phone and a callsign.",
        "url": "/players?collection=family",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    return _emit_notification(event)


def _notification_events(limit: int = NOTIFICATION_EVENT_LIMIT) -> list[dict]:
    events: list[dict] = []
    try:
        with open(NOTIFICATIONS_LOG, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    event = json.loads(line)
                except Exception:
                    continue
                if isinstance(event, dict):
                    events.append(event)
    except Exception:
        return []
    return events[-limit:]


def _emit_notification(event: dict) -> dict:
    event = dict(event)
    event.setdefault("id", f"{event.get('game')}:{time.strftime('%Y-%m-%dT%H:%M:%S')}")
    NOTIFICATIONS_LOG.parent.mkdir(parents=True, exist_ok=True)
    with open(NOTIFICATIONS_LOG, "a", encoding="utf-8") as f:
        f.write(json.dumps(event) + "\n")
        f.flush()
        os.fsync(f.fileno())
    return event


def _score_notification_copy(kind: str, slug: str, initials: str, score: int, dethroned: list) -> tuple[str, str]:
    title = (_game_card(slug) or {}).get("title") or slug
    if kind == "pioneer":
        return f"🏆 First score on {title}!", f"{initials} just scored {score} on {slug} - the board has its first entry!"
    if kind == "personal_best":
        return f"🎯 New personal best for {initials}!", f"{initials} scored {score} on {slug} - a new personal best!"
    if kind == "made_board":
        return f"🏅 {initials} made the board on {slug}!", f"{initials} scored {score} and cracked the top {MAX_SCORES} on {slug}!"
    taken = ", ".join(f"#{e.get('old_rank')}" for e in dethroned) if dethroned else "someone"
    return f"🔥 {initials} scored {score} on {slug}!", f"{initials} just dethroned {taken} on {slug}!"


def _emit_score_notification(d: Path, initials: str, score: int, result: dict, prefs: dict | None = None) -> list[dict]:
    """Encouraging notification for a game/high-score event, if the user opted in.

    The event deep-links straight to the game page. Family (multiplayer) games are
    gated by the multiplayer toggle; solo board events by the high-score/game toast
    toggle. Notifications can be turned off entirely through the prefs file, and a
    per-game override can mute one title. The scheduled family-game nudge is emitted
    by the events endpoint (``api_notification_events``), never by a score landing.
    """
    prefs = _notification_prefs() if prefs is None else prefs
    if not prefs.get("enabled"):
        return []
    kind = None
    if result.get("pioneer"):
        kind = "pioneer"
    elif result.get("personal_best"):
        kind = "personal_best"
    elif result.get("made_board"):
        kind = "made_board"
    elif result.get("dethroned"):
        kind = "dethroned"
    if kind is None:
        return []
    collection = _collection_of(d.name)
    if collection == "family":
        gate_key = "multiplayer_encourage"
    elif kind in ("pioneer", "personal_best"):
        gate_key = "high_score_toast"
    else:
        gate_key = "game_toast"
    if not _notification_game_enabled(prefs, d.name):
        return []
    if not prefs.get(gate_key):
        return []
    slug = d.name
    title, body = _score_notification_copy(kind, slug, initials, score, result.get("dethroned") or [])
    event = {
        "id": f"{slug}:{time.strftime('%Y-%m-%dT%H:%M:%S')}:{score}",
        "game": slug,
        "kind": kind,
        "title": title,
        "body": body,
        "url": f"/play/{slug}",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    return [_emit_notification(event)]


def _game_dir(slug: str) -> Path | None:
    if not SLUG_RE.match(slug or ""):
        return None
    d = (GAMES_DIR / slug).resolve()
    try:
        d.relative_to(GAMES_DIR.resolve())
    except ValueError:
        return None
    return d


def _playable_file(d: Path) -> Path | None:
    """The frozen game payload: playable game.html or a code-kind game.py."""
    for name in ("game.html", "game.py"):
        p = d / name
        if p.exists():
            return p
    return None


def _read_json(path: Path, default):
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except Exception:
        return default
    if default is None:
        # ``None`` means "whatever JSON gives me, or nothing", not "must be None".
        return data
    return data if isinstance(data, type(default)) else default


def _write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


COLLECTIONS = ("arcade", "family")


def _collection(raw) -> str:
    value = str(raw or "arcade").strip().lower()
    return value if value in COLLECTIONS else "arcade"


def _collection_slugs(collection: str = "arcade") -> set[str]:
    """Games that count for one collection's boards and player stats.

    ``arcade`` is the curated benchmark shelf (Family Games excluded, they have
    their own board); ``family`` is the Family Games a family admin published.
    Games still in testing collect scores but are not on the scoreboard yet.
    """
    if collection == "family":
        return family.slugs_in(("published",))
    return set(load_curated()) - family.all_slugs()


def _collection_of(slug: str) -> str:
    return "family" if family.is_family(slug) else "arcade"


def _rating_stats(game_dir: Path) -> dict:
    """Average stars, counting each named voter once (their latest vote).

    The Family Games shelf only shows games the family rates highly, so one
    member tapping five stars ten times must not count as ten votes. Votes
    without a voter (the public page before a callsign is set) still count
    individually, as before.
    """
    votes = _read_json(game_dir / "ratings.json", {}).get("votes", [])
    latest: dict[str, int] = {}
    anonymous: list[int] = []
    for v in votes:
        if not isinstance(v, dict):
            continue
        try:
            value = int(v.get("stars", 0) or 0)
        except (TypeError, ValueError):
            continue
        if not 1 <= value <= 5:
            continue
        voter = str(v.get("by") or "").strip().upper()
        if voter:
            latest[voter] = value
        else:
            anonymous.append(value)
    stars = [*latest.values(), *anonymous]
    count = len(stars)
    return {"count": count, "average": round(sum(stars) / count, 2) if count else 0.0}


def _clean_initials(raw) -> str:
    return re.sub(r"[^A-Za-z0-9]", "", str(raw or ""))[:3].upper()


def _hour_of(stamp: str) -> int | None:
    try:
        return int(str(stamp or "")[11:13])
    except (TypeError, ValueError, IndexError):
        return None


def _player_rank(scores: list, initials: str, player_id: str | None = None) -> int | None:
    """Best (lowest) 1-based rank of this player in a top-5 board.

    A stable player_id wins over a callsign: two family members can share
    initials, and a display-name change can change initials without losing
    their history.
    """
    best = None
    for i, s in enumerate(scores):
        if not isinstance(s, dict):
            continue
        matches = bool(player_id) and str(s.get("player_id") or "") == player_id
        if not matches:
            matches = str(s.get("initials", "")).upper() == initials
        if matches:
            best = i + 1 if best is None else min(best, i + 1)
    return best


def _board_identity(entry: dict) -> str:
    """Stable per-player board key: a real player_id wins over initials.

    Two family members can share initials, and a display-name change can change
    initials without losing their history, so the player_id is the stable key.
    """
    return str(entry.get("player_id") or "").strip() or str(entry.get("initials") or "").upper()


def _dethroned_from_boards(prior: list, now: list, desc: bool) -> list[dict]:
    """Who lost a place on the top board because of a score that just landed.

    ``prior`` is the board before the new score was stored, ``now`` the board
    after. A player is dethroned when they were on the board before and either
    dropped off entirely or fell to a worse (higher) rank. Both boards are
    re-sorted here so the helper does not depend on the caller's ordering, and a
    player with several rows is compared by their best one, so a score never
    reports its own submitter as dethroned.
    """
    prior_board = sorted(
        (s for s in prior if isinstance(s, dict)),
        key=lambda s: int(s.get("score", 0) or 0),
        reverse=bool(desc),
    )[:MAX_SCORES]
    now_board = sorted(
        (s for s in now if isinstance(s, dict)),
        key=lambda s: int(s.get("score", 0) or 0),
        reverse=bool(desc),
    )[:MAX_SCORES]
    now_rank: dict[str, int] = {}
    for i, s in enumerate(now_board):
        now_rank.setdefault(_board_identity(s), i + 1)
    dethroned: list[dict] = []
    for i, s in enumerate(prior_board):
        old_rank = i + 1
        new_rank = now_rank.get(_board_identity(s))
        if new_rank is None or new_rank > old_rank:
            dethroned.append(
                {
                    "player_id": str(s.get("player_id") or "") or None,
                    "initials": str(s.get("initials") or ""),
                    "old_rank": old_rank,
                    "new_rank": new_rank,
                }
            )
    return dethroned


def _empty_stats(initials: str) -> dict:
    return {
        "initials": initials,
        "games_scored": 0,
        "submits": 0,
        "boards": 0,
        "podiums": 0,
        "crowns": 0,
        "crown_games": 0,
        "personal_bests": 0,
        "pioneered": 0,
        "night_owl": False,
        "high_roller": False,
        "best_score": 0,
        "games_rated": 0,
        "gave_five_stars": False,
        "total_games": 0,
    }


def _accumulate_game(stats: dict, scores: list, bests: dict, mine: dict, votes: list) -> None:
    """Fold one published game into a player's aggregate stats.

    Night Owl / High Roller are evaluated from the durable per-player ledger
    (max_ever, night_owl_at) so they survive board turnover; the current
    top-5 scan stays as a fallback for ledgers written before those fields
    existed. Board position (boards/podiums/crowns) is always read live from
    today's top-five - crowns are current, never a lifetime tally.
    """
    initials = stats["initials"]
    stats["total_games"] += 1
    my_count = int(mine.get("count", 0) or 0)
    if my_count:
        stats["games_scored"] += 1
        stats["submits"] += my_count
        stats["personal_bests"] += int(mine.get("pbs", 0) or 0)
        stats["best_score"] = max(stats["best_score"], int(mine.get("best", 0) or 0))
    if bests.get("first_by") == initials:
        stats["pioneered"] += 1
    if mine.get("night_owl_at"):
        stats["night_owl"] = True
    if int(mine.get("max_ever", 0) or 0) >= HIGH_ROLLER_SCORE:
        stats["high_roller"] = True
    for s in scores:
        if not isinstance(s, dict) or str(s.get("initials", "")).upper() != initials:
            continue
        try:
            hour = _hour_of(s.get("at", ""))
            if hour is not None and NIGHT_OWL_START <= hour < NIGHT_OWL_END:
                stats["night_owl"] = True
            if int(s.get("score", 0) or 0) >= HIGH_ROLLER_SCORE:
                stats["high_roller"] = True
        except (TypeError, ValueError):
            pass
    rank = _player_rank(scores, initials)
    if rank is not None:
        stats["boards"] += 1
        if rank <= 3:
            stats["podiums"] += 1
        if rank == 1:
            stats["crowns"] += 1
            stats["crown_games"] += 1
    my_votes = [
        v for v in votes if isinstance(v, dict) and str(v.get("by", "")).upper() == initials and v.get("stars")
    ]
    if my_votes:
        stats["games_rated"] += 1
        if any(int(v.get("stars", 0) or 0) == 5 for v in my_votes):
            stats["gave_five_stars"] = True


def player_stats(initials: str, player_id: str | None = None, collection: str = "arcade") -> dict:
    """Aggregate one player's cross-game stats + achievements.

    Reads every published game's scores/bests/ratings; purely derived, so it
    stays correct no matter when games were published or removed. When a
    stable player_id is supplied, the durable per-id ledger is preferred over
    the callsign entry, so changing a display name does not lose history.
    """
    initials = (initials or "").upper()
    player_id = (player_id or "").strip()[:64]
    stats = _empty_stats(initials)
    stats["player_id"] = player_id or None
    stats["per_game"] = []
    stats["collection"] = collection
    if not GAMES_DIR.exists():
        stats["achievements"] = evaluate(stats)
        return stats
    curated = _collection_slugs(collection)
    for child in sorted(GAMES_DIR.iterdir()):
        if not child.is_dir() or child.name not in curated or _playable_file(child) is None:
            continue
        meta = _read_json(child / "meta.json", {})
        score_state = _read_json(child / "scores.json", {})
        scores = score_state.get("scores", [])
        bests = score_state.get("bests")
        if not isinstance(bests, dict):
            bests = _read_json(child / "bests.json", {})
        players = bests.get("players", {}) if isinstance(bests.get("players"), dict) else {}
        by_id = bests.get("players_by_id", {}) if isinstance(bests.get("players_by_id"), dict) else {}
        mine = by_id.get(player_id, {}) if player_id and isinstance(by_id.get(player_id), dict) else {}
        if not mine:
            mine = players.get(initials, {}) if isinstance(players.get(initials), dict) else {}
        votes = _read_json(child / "ratings.json", {}).get("votes", [])

        _accumulate_game(stats, scores, bests, mine, votes)
        my_count = int(mine.get("count", 0) or 0)
        rank = _player_rank(scores, initials, player_id or None)
        stats["per_game"].append(
            {
                "slug": child.name,
                "title": meta.get("title") or child.name,
                "my_best": int(mine.get("best", 0) or 0) if my_count else None,
                "my_rank": rank,
                "my_plays": my_count,
                "top_score": scores[0].get("score") if scores else None,
                "top_initials": scores[0].get("initials") if scores else None,
            }
        )
    stats["per_game"].sort(key=lambda r: (-(r["my_best"] or 0), r["title"]))
    stats["achievements"] = evaluate(stats)
    stats["unlocked_count"] = sum(1 for a in stats["achievements"] if a["unlocked"])
    return stats


def list_players(collection: str = "arcade") -> list:
    """Enumerate every known callsign with cross-game standings.

    Standings rank by achievements, #1 finishes, machines played and scores
    submitted - never by summed raw scores, since every machine's score scale
    is its own. Callsigns come from each game's durable bests.players ledger
    (falling back to legacy bests.json), the current top-five, and ratings.
    """
    if not GAMES_DIR.exists():
        return []
    games = []
    total_games = 0
    curated = _collection_slugs(collection)
    for child in sorted(GAMES_DIR.iterdir()):
        if not child.is_dir() or child.name not in curated or _playable_file(child) is None:
            continue
        total_games += 1
        score_state = _read_json(child / "scores.json", {})
        scores = score_state.get("scores", [])
        bests = score_state.get("bests")
        if not isinstance(bests, dict):
            bests = _read_json(child / "bests.json", {})
        players = bests.get("players", {}) if isinstance(bests.get("players"), dict) else {}
        votes = _read_json(child / "ratings.json", {}).get("votes", [])
        games.append((scores, bests, players, votes))

    agg: dict[str, dict] = {}
    for scores, bests, players, votes in games:
        seen: set[str] = set()
        seen.update(str(k) for k in players)
        for s in scores:
            if isinstance(s, dict) and s.get("initials"):
                seen.add(str(s["initials"]))
        for v in votes:
            if isinstance(v, dict) and v.get("by"):
                seen.add(str(v["by"]))
        if bests.get("first_by"):
            seen.add(str(bests["first_by"]))
        for raw in sorted(seen):
            initials = _clean_initials(raw)
            if not initials:
                continue
            stats = agg.get(initials)
            if stats is None:
                stats = _empty_stats(initials)
                agg[initials] = stats
            mine = players.get(initials, {}) if isinstance(players.get(initials), dict) else {}
            _accumulate_game(stats, scores, bests, mine, votes)

    rows = list(agg.values())
    for stats in rows:
        stats["total_games"] = total_games
        stats["achievements"] = evaluate(stats)
        stats["unlocked_count"] = sum(1 for a in stats["achievements"] if a["unlocked"])
    rows.sort(
        key=lambda p: (
            -p["unlocked_count"],
            -p["crowns"],
            -p["podiums"],
            -p["games_scored"],
            -p["submits"],
            p["initials"],
        )
    )
    return rows


def _higher_is_better(d: Path) -> bool:
    """Whether this game's gameplay scoreboard ranks higher scores first.

    Kept separate from the benchmark score (always higher-is-better): a
    lower-is-better game (e.g. a time attack) stores raw scores but sorts
    and reports its board lowest-first. Defaults to True.
    """
    meta = _read_json(d / "meta.json", {})
    return meta.get("higher_is_better") is not False


def _game_card(slug: str) -> dict | None:
    d = _game_dir(slug)
    if d is None or _playable_file(d) is None:
        return None
    meta = _read_json(d / "meta.json", {})
    scores = _read_json(d / "scores.json", {}).get("scores", [])
    html_file = d / "game.html"
    mobile = {"score": 0, "ready": False, "reasons": []}
    if html_file.is_file():
        with contextlib.suppress(OSError):
            mobile = assess_html(html_file.read_text(encoding="utf-8", errors="replace"))
    card = {
        "slug": slug,
        "title": meta.get("title") or slug,
        "test_id": meta.get("test_id", ""),
        "test_label": meta.get("test_label", meta.get("label", "")),
        "label": meta.get("label", meta.get("test_label", "")),
        "category": meta.get("category", ""),
        "type": meta.get("type", ""),
        "kind": meta.get("kind", ""),
        "model": meta.get("model", ""),
        "benchmark_score": meta.get("benchmark_score"),
        "max_score": meta.get("max_score"),
        "higher_is_better": meta.get("higher_is_better") is not False,
        "metric": meta.get("metric", "score"),
        "run_id": meta.get("run_id", ""),
        "lang": meta.get("lang", ""),
        "benchmark_date": meta.get("benchmark_date", ""),
        "published_at": meta.get("published_at", ""),
        "plays": int(meta.get("plays", 0) or 0),
        "top_score": scores[0] if scores else None,
        "score_count": len(scores),
        "rating": _rating_stats(d),
        "mobile_score": int(mobile.get("score", 0) or 0),
        "mobile_ready": bool(mobile.get("ready")),
    }
    if family.is_family(slug):
        card.update(
            {
                "collection": "family",
                "family_state": family.state_of(slug),
                "source": family.source(slug),
                "tagline": meta.get("tagline", ""),
                "description": meta.get("description", ""),
                "emoji": meta.get("emoji", ""),
                "art": meta.get("art") if isinstance(meta.get("art"), dict) else None,
                "genre": meta.get("genre", ""),
                "ages": meta.get("ages", ""),
                "players": meta.get("players", ""),
                "party": bool(meta.get("party")),
                "tv_path": meta.get("tv_path") or ("/tv" if meta.get("party") else None),
                "how_to": meta.get("how_to") if isinstance(meta.get("how_to"), list) else [],
                "version": meta.get("version"),
                "mobile_ready": True if meta.get("mobile_native") else card["mobile_ready"],
                "mobile_compatible": meta.get("mobile_compatible") is True,
            }
        )
    else:
        card["collection"] = "arcade"
    return card


def list_games(category: str | None = None, sort: str | None = None) -> list:
    if not GAMES_DIR.exists():
        return []
    cards = []
    curated = _collection_slugs("arcade")
    for child in sorted(GAMES_DIR.iterdir()):
        if child.is_dir() and child.name in curated:
            card = _game_card(child.name)
            if card:
                cards.append(card)
    if category:
        want = category.strip().lower()
        cards = [c for c in cards if (c.get("category") or "").lower() == want]
    mode = (sort or "benchmark").strip().lower()
    if mode == "family":
        cards.sort(key=lambda c: (-float((c.get("rating") or {}).get("average") or 0), -int((c.get("rating") or {}).get("count") or 0), c["title"] or ""))
    elif mode == "plays":
        cards.sort(key=lambda c: (-int(c.get("plays") or 0), -(c["benchmark_score"] or 0), c["title"] or ""))
    elif mode == "title":
        cards.sort(key=lambda c: (c["title"] or "").lower())
    else:
        # Group by category server-side (order by category, then benchmark
        # quality within it) so the index can render grouped sections without
        # reshuffling.
        cards.sort(key=lambda c: ((c.get("category") or "").lower(), -(c["benchmark_score"] or 0), c["title"] or ""))
    return cards


@app.before_request
def _no_guessing():
    if visitors.locked_out(request):
        return jsonify({"success": False, "error": "Too many codes that lead nowhere. Ask for the link, or try again in an hour."}), 429
    return None


@app.after_request
def _count_wrong_codes(resp):
    visitors.note_answer(request, resp.status_code)
    return resp


def _rooms_for_asker(rooms: list[dict]) -> list[dict]:
    """The running games, for somebody at home. A visitor sees only the one whose code they already have."""
    if visitors.at_home(request):
        return rooms
    known = re.sub(r"[^A-Za-z0-9]", "", request.args.get("code") or "").upper()
    return [r for r in rooms if known and r.get("code") == known]


@app.after_request
def _no_store_static(resp):
    # A route that chose its own caching (the cacheable game pages) keeps it.
    if "Cache-Control" in resp.headers:
        return resp
    if request.path.startswith(("/static/", "/api/party/rooms")) or resp.mimetype == "text/html":
        resp.headers["Cache-Control"] = "no-store"  # a room snapshot is never reused either
    return resp


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "games": len(list_games())})


@app.route("/", methods=["GET"])
def index():
    return render_template("index.html", games=list_games())


def _is_playable(slug: str) -> bool:
    """A benchmark game on the curated shelf, or a family game in testing/published."""
    if family.is_family(slug):
        return family.state_of(slug) in family.PLAYABLE_STATES
    return is_curated(slug)


def _launch_lang(meta: dict) -> str:
    """Language tag for the sandbox, from the benchmark record's own meta.

    Empty means 'unstated' - the key is then omitted from the launch payload
    so the sandbox applies its own default instead of us hardcoding one.
    """
    return (meta.get("lang") or "").strip().lower()


def detect_game_keys(code: str) -> dict:
    """Smart keys: which controls a code-kind game actually uses.

    Scans the frozen source for pygame ``K_*`` constants and groups them
    into overlay clusters (arrows D-pad, WASD, space/enter/esc, extras).
    The play page renders only the clusters the game uses, plus the
    keyboard (high-score entry) and exit buttons. Empty/unreadable code
    returns every cluster (safe fallback = current full key set).
    """
    tokens = set(re.findall(r"K_([A-Z0-9]+)", code or ""))
    if not tokens:
        return {"arrows": True, "wasd": True, "space": True, "enter": True, "esc": True, "other": []}
    arrows = bool(tokens & {"UP", "DOWN", "LEFT", "RIGHT"})
    wasd = bool(tokens & {"W", "A", "S", "D"})
    # Extra single-letter keys (pause, mute, restart, ...). WASD ride
    # in their own cluster; everything else becomes compact buttons.
    other = sorted({t.lower() for t in tokens if len(t) == 1 and t.isalpha()} - {"w", "a", "s", "d"})[:6]
    return {
        "arrows": arrows,
        "wasd": wasd,
        "space": "SPACE" in tokens,
        "enter": bool(tokens & {"RETURN", "KP_ENTER"}),
        "esc": "ESCAPE" in tokens,
        "other": other,
    }


def _run_hint(lang: str) -> dict:
    """Human run instructions for a code-kind game, keyed by its language.

    Unknown/unstated languages get a generic sandbox-first hint; only
    python mentions pip/pygame (its own ecosystem facts).
    """
    name = f" ({lang})" if lang else ""
    short = f"🖥️ Desktop app{name} - play it live above, right in your browser, or download it below"
    if lang == "python":
        long = (
            "🎮 Press ▶ Play above to run it live in your browser, "
            "or download it below and run locally (pip install pygame), "
            "then enter your score by hand"
        )
    else:
        long = (
            "🎮 Press ▶ Play above to run it live in your browser, "
            "or download it below to run it yourself, then enter your score by hand"
        )
    return {"short": short, "long": long}


@app.route("/play/<slug>", methods=["GET"])
def play(slug):
    d = _game_dir(slug)
    if d is None or not _is_playable(slug) or _playable_file(d) is None:
        return render_template("index.html", games=list_games(), error=f"Game '{slug}' not found."), 404
    card = _game_card(slug)
    meta = _read_json(d / "meta.json", {})
    with _lock:
        meta["plays"] = int(meta.get("plays", 0) or 0) + 1
        _write_json(d / "meta.json", meta)
        card["plays"] = meta["plays"]
    room_code = (request.args.get("room") or request.args.get("code") or "").strip()
    og = _family_og(meta, slug.removeprefix(family.SLUG_PREFIX), room_code) if family.is_family(slug) else None
    if meta.get("score_bridge"):
        # A touch game (the family games): the lean full-screen page, in the
        # family app and in a plain browser alike (a join link or QR code
        # opened on a phone). The cabinet page around it -- header, scores,
        # details -- made the game scroll inside a page that scrolled too.
        # The player's details go to the game in the URL fragment so the game
        # page itself stays one cacheable URL.
        fragment = urllib.parse.urlencode(
            {k: v for k, v in request.args.items() if k in ("embed", "player", "name", "safe", "home", "room", "code")}
        )
        return render_template("play_touch.html", card=card, fragment=fragment,
                               standalone=not request.args.get("embed"), og=og)
    scores = _read_json(d / "scores.json", {}).get("scores", [])
    kind = meta.get("kind") or ("code" if (d / "game.py").exists() else "playable")
    code_text = (d / "game.py").read_text(encoding="utf-8", errors="replace") if (d / "game.py").exists() else ""
    code_lang = _launch_lang(meta)
    return render_template(
        "play.html",
        card=card,
        meta=meta,
        scores=scores,
        prompt=meta.get("prompt", ""),
        validation=(meta.get("validation") or {}).get("breakdown", {}),
        kind=kind,
        code_text=code_text,
        code_lang=code_lang,
        run_hint=_run_hint(code_lang),
        smart_keys=detect_game_keys(code_text) if kind == "code" else None,
        has_screenshot=(d / "screenshot.png").exists(),
        score_bridge=bool(meta.get("score_bridge")),
        og=og,
    )


@app.route("/play/<slug>/app.webmanifest", methods=["GET"])
def play_manifest(slug):
    """What a phone needs to put one family game on its home screen and open it full screen, like an app."""
    if _game_dir(slug) is None or not _is_playable(slug) or not family.is_family(slug):
        return jsonify({"error": "game not found"}), 404
    card = _game_card(slug)
    page = f"/play/{slug}"
    resp = jsonify({
        "id": page, "name": card["title"], "short_name": card["title"], "start_url": page, "scope": page,
        "display": "fullscreen", "display_override": ["fullscreen", "standalone"],
        "background_color": "#120a2e", "theme_color": "#120a2e", "categories": ["games", "kids"],
        "icons": [{"src": f"{page}/icon.svg", "sizes": "any", "type": "image/svg+xml", "purpose": purpose}
                  for purpose in ("any", "maskable")],
    })
    resp.mimetype = "application/manifest+json"
    return resp


@app.route("/play/<slug>/icon.svg", methods=["GET"])
def play_icon(slug):
    """A family game's own icon: its picture on its colours."""
    d = _game_dir(slug)
    if d is None or not _is_playable(slug) or not family.is_family(slug):
        return jsonify({"error": "game not found"}), 404
    icon = family.icon_svg(_read_json(d / "meta.json", {}), bare=request.args.get("bare") == "1")
    return Response(icon, mimetype="image/svg+xml",
                    headers={"Cache-Control": "public, max-age=3600"})


@app.route("/og/family/<name>.png", methods=["GET"])
def family_og_image(name):
    """1200x630 share image for a family game, drawn once and cached."""
    if not family.NAME_RE.match(name or "") and name != "games":
        return jsonify({"error": "not found"}), 404
    data = _family_og_image(name)
    if data is None:
        return jsonify({"error": "not found"}), 404
    resp = Response(data, mimetype="image/png")
    resp.headers["Cache-Control"] = "public, max-age=86400, immutable"
    return resp


@app.route("/games", methods=["GET"])
def phone_home_page():
    """Every published family game on a phone, with no TV and no account: tap one, or type a code.

    A phone can put this page on its home screen (``/games/app.webmanifest``); a game opened from
    here gets a way back (``home=1``, see the kit's ``canLeave``).
    """
    shelves: dict[bool, list[dict]] = {True: [], False: []}
    for slug in sorted(family.all_slugs()):
        card = _game_card(slug) if family.state_of(slug) == "published" else None
        if card is None:
            continue
        meta = _read_json(_game_dir(slug) / "meta.json", {})
        players = str(meta.get("players") or "1")
        start, end = family.colours(meta)
        on_tv = next((tv.key for tv in tv_games.GAMES.values() if tv.slug == slug), None)
        shelves[players != "1"].append({
            "picture": f"/static/tv/{on_tv}.svg" if on_tv else f"/play/{slug}/icon.svg?bare=1",
            "slug": slug, "title": card["title"], "tagline": card.get("tagline", ""), "ages": meta.get("ages") or "4+",
            "who": "1 player" if players == "1" else f"{players.replace('-', ' to ')} players", "start": start, "end": end})
    ua = request.headers.get("User-Agent", "")
    offer = os.environ.get("FAMILY_GAMES_APK_URL", "") if "Android" in ua and "FamilyGamesApp/" not in ua else ""
    room_code = (request.args.get("room") or request.args.get("code") or "").strip()
    og = _family_og({"title": "Family Games", "tagline": "Play together on Alpaca Arcade."}, "games", room_code)
    return render_template("phone_home.html", app_url=offer, shelves=(
        ("Play together", "big", shelves[True]), ("Play on your own", "small", shelves[False])), og=og)


@app.route("/games/scores", methods=["GET"])
def phone_scores_page():
    """Who won what, on a phone: the games it played in and the people it played with."""
    return render_template("family_scores.html")


@app.route("/api/family/scores", methods=["GET"])
def api_family_scores():
    """Finished matches and a scoreboard.

    Anybody on the internet can ask, and these are the names of a family: a phone hears only about
    matches it played in (it proves that with the id it plays with, which nobody else is ever told).
    Jarvis, with the admin token, hears about all of them.
    """
    return jsonify({"success": True, **results.scores(request.headers.get("X-Device-Id"), everybody=_admin_ok())})


@app.route("/api/family/people/<int:number>", methods=["POST"])
def api_family_person(number: int):
    """Jarvis only: another ``name``, ``kind`` (family or guest), or ``same_as`` (they have a new phone)."""
    if not _admin_ok():
        return jsonify({"success": False, "error": "unauthorized"}), 401
    body = request.get_json(silent=True) or {}
    try:
        found = results.change_person(number, name=body.get("name"), kind=body.get("kind"), same_as=body.get("same_as"))
    except ValueError as exc:
        return jsonify({"success": False, "error": str(exc)}), 400
    return (jsonify({"success": True}), 200) if found else (jsonify({"success": False, "error": "no such person"}), 404)


@app.route("/games/app.webmanifest", methods=["GET"])
def phone_home_manifest():
    """All games as one app on the home screen; its scope covers the games and the join links."""
    resp = jsonify({
        "id": "/games", "name": "Family Games", "short_name": "Family Games", "start_url": "/games", "scope": "/",
        "display": "fullscreen", "display_override": ["fullscreen", "standalone"],
        "background_color": "#140b30", "theme_color": "#140b30", "categories": ["games", "kids"],
        "icons": [{"src": "/games/icon.svg", "sizes": "any", "type": "image/svg+xml", "purpose": purpose}
                  for purpose in ("any", "maskable")],
    })
    resp.mimetype = "application/manifest+json"
    return resp


@app.route("/.well-known/assetlinks.json", methods=["GET"])
def android_app_links():
    """Lets the Family Games app open invitations by itself. ``FAMILY_GAMES_APP_CERT`` is the public
    SHA-256 fingerprint of the key the app is signed with; without it links open in the browser."""
    cert = os.environ.get("FAMILY_GAMES_APP_CERT", "").strip().upper()
    if not re.fullmatch(r"([0-9A-F]{2}:){31}[0-9A-F]{2}", cert):
        return jsonify([])
    return jsonify([{"relation": ["delegate_permission/common.handle_all_urls"],
                     "target": {"namespace": "android_app", "package_name": "com.jarvis.familygames",
                                "sha256_cert_fingerprints": [cert]}}])


@app.route("/games/icon.svg", methods=["GET"])
def phone_home_icon():
    icon = family.icon_svg({"emoji": "\U0001F3B2", "art": {"from": "#7c5cff", "to": "#ff6bcb"}})
    return Response(icon, mimetype="image/svg+xml", headers={"Cache-Control": "public, max-age=3600"})


@app.route("/api/games/by-code/<code>", methods=["GET"])
def api_game_by_code(code: str):
    """Which game a code belongs to, so one box takes the codes of all games."""
    if not _tv_rate_ok("code", 20):
        return jsonify({"error": "Too many tries. Wait a minute."}), 429
    waiting = party.presence.table_game(code)
    for tv in tv_games.GAMES.values():
        if waiting == tv.slug or tv.has_room(code):
            return jsonify({"game": tv.key, "url": tv.join_url("", tv.engine._clean_code(code))})
    return jsonify({"error": "No game with that code. Check the letters, or ask for a new code."}), 404


@app.route("/game/<slug>/index.html", methods=["GET"])
def serve_game(slug):
    d = _game_dir(slug)
    if d is None or not (d / "game.html").exists():
        return jsonify({"error": "game not found"}), 404
    html = (d / "game.html").read_text(encoding="utf-8", errors="replace")
    meta = _read_json(d / "meta.json", {})
    # Phone-first games lay themselves out; the fit shim would only fight them.
    if meta.get("mobile_native") and assess_html(html).get("ready"):
        # Cached on the phone and revalidated by ETag: a repeat launch starts
        # from the local copy, and a new version of the game is picked up on
        # the launch after it ships.
        resp = Response(html, mimetype="text/html")
        resp.set_etag(hashlib.sha256(html.encode("utf-8")).hexdigest()[:32])
        if meta.get("party"):
            # A live game everyone plays together must never run an old copy: one browser kept a
            # stale page for a week ("stale-while-revalidate") and broke a game until it was
            # hard-refreshed. Always revalidated; an unchanged page is a tiny 304.
            resp.headers["Cache-Control"] = "no-cache"
        else:
            resp.headers["Cache-Control"] = "public, max-age=60, stale-while-revalidate=604800"
        return resp.make_conditional(request)
    return Response(prepare_playable_html(html), mimetype="text/html")


@app.route("/game/<slug>/three.min.js", methods=["GET"])
def serve_game_three(slug):
    d = _game_dir(slug)
    if d is None or not (d / "game.html").is_file():
        return jsonify({"error": "game not found"}), 404
    bundle = Path(__file__).resolve().parent.parent / "three.min.js"
    if not bundle.is_file():
        return jsonify({"error": "Three.js bundle not installed"}), 404
    return send_file(bundle, mimetype="application/javascript")


@app.route("/game/<slug>/game.py", methods=["GET"])
def serve_game_code(slug):
    d = _game_dir(slug)
    if d is None or not (d / "game.py").exists():
        return jsonify({"error": "game not found"}), 404
    return send_file(d / "game.py", mimetype="text/plain", as_attachment=True, download_name=f"{slug}.py")


@app.route("/api/games/<slug>/launch", methods=["POST"])
def launch_game(slug):
    """Run a code-kind game in the Alpaca UI sandbox (same one the Tests
    page uses) and return the browser-facing noVNC launcher URL.

    The sandbox lives in the web backend, so this proxies server-side
    (the browser can't reach across origins). Spinning up the container
    takes a while - callers should show a loading state (up to ~2 min).
    """
    import uuid

    d = _game_dir(slug)
    if d is None or not (d / "game.py").exists():
        return jsonify({"error": "no runnable code game found for this slug"}), 404
    meta = _read_json(d / "meta.json", {})
    code = (d / "game.py").read_text(encoding="utf-8", errors="replace")
    # 2 h session lifetime: the sandbox container's PID1 sleep expires at
    # timeout+60 s and reaps the session, so the 10 min default would kill
    # long play sessions mid-game with no message.
    payload_obj: dict = {
        "code": code,
        "name": f"alpaca-arcade-{uuid.uuid4().hex}",
        "exclusive": False,
        "timeout": 7200,
    }
    if _launch_lang(meta):
        payload_obj["lang"] = _launch_lang(meta)
    payload = json.dumps(payload_obj).encode("utf-8")
    req = urllib.request.Request(
        f"{WEB_BASE}/api/sandbox/serve_ui", data=payload, headers={"Content-Type": "application/json"}
    )
    try:
        with urllib.request.urlopen(req, timeout=150) as resp:
            res = json.loads(resp.read().decode("utf-8"))
    except Exception as e:
        return jsonify({"error": f"sandbox launch failed: {str(e)[:200]}"}), 502
    if res.get("error") or not res.get("container_id"):
        return jsonify({"error": str(res.get("error") or "sandbox refused the launch")[:200]}), 502
    launcher_url = _browser_launcher_url(res["container_id"])
    return jsonify({"success": True, "launcher_url": launcher_url, "container_id": res["container_id"]})


@app.route("/api/games/<slug>/stop", methods=["POST"])
def stop_game(slug):
    """Stop a sandbox container started by launch_game.

    The embedded launcher hides its own Stop button, and the arcade page
    never called stop_serve - so every Play leaked a container. The
    play page calls this when relaunching (kills the previous session)
    and on pagehide (fire-and-forget, so exiting stops the sandbox).
    """
    data = request.get_json(silent=True) or {}
    cid = data.get("container_id")
    if not cid:
        return jsonify({"error": "No container_id provided"}), 400
    score_sync = None
    d = _game_dir(slug)
    preview = bool(data.get("preview"))
    if d is not None and _playable_file(d) is not None:
        try:
            score_sync, _ = _capture_container_score(d, cid, store=not preview)
        except Exception as e:
            score_sync = {"success": False, "error": f"final score sync failed: {str(e)[:200]}"}
    payload = json.dumps({"container_id": cid}).encode("utf-8")
    req = urllib.request.Request(
        f"{WEB_BASE}/api/sandbox/stop_serve", data=payload, headers={"Content-Type": "application/json"}
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            res = json.loads(resp.read().decode("utf-8"))
    except Exception as e:
        return jsonify({"error": f"sandbox stop failed: {str(e)[:200]}", "score_sync": score_sync}), 502
    if score_sync is not None:
        res["score_sync"] = score_sync
    return jsonify(res)


@app.route("/api/sandbox/ui_inner_status", methods=["POST"])
def sandbox_ui_inner_status():
    """Relay a launcher noVNC-state beacon to the web backend.

    The public proxy maps /api/* to the arcade, not the web backend -
    so the launcher page's relative beacon would 404. Proxy it
    server-side (same pattern as stop_game).
    """
    data = request.get_json(silent=True) or {}
    payload = json.dumps(
        {
            "container_id": data.get("container_id"),
            "state": data.get("state"),
            "detail": data.get("detail", ""),
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        f"{WEB_BASE}/api/sandbox/ui_inner_status", data=payload, headers={"Content-Type": "application/json"}
    )
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            res = json.loads(resp.read().decode("utf-8"))
    except Exception as e:
        return jsonify({"error": f"inner-status relay failed: {str(e)[:200]}"}), 502
    return jsonify(res)


def _proxy_sandbox(path: str):
    """Proxy a sandbox endpoint from the web backend (server-side relay).

    The public proxy maps /api/* to the arcade, not the web backend -
    so the launcher page's relative /api/sandbox/* calls would 404.
    Relay them server-side so the key bar, log, screenshot, restart
    and stop controls all work from the arcade domain.
    """
    data = request.get_json(silent=True) or {}
    payload = json.dumps(data).encode("utf-8")
    req = urllib.request.Request(f"{WEB_BASE}{path}", data=payload, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            res = json.loads(resp.read().decode("utf-8"))
    except Exception as e:
        return jsonify({"error": f"sandbox {path} failed: {str(e)[:200]}"}), 502
    return jsonify(res)


@app.route("/api/sandbox/ui/exec", methods=["POST"])
def sandbox_ui_exec():
    """Relay launcher terminal exec to the web backend."""
    return _proxy_sandbox("/api/sandbox/ui/exec")


@app.route("/api/sandbox/ui/status", methods=["POST"])
def sandbox_ui_status():
    """Relay launcher status to the web backend."""
    return _proxy_sandbox("/api/sandbox/ui/status")


@app.route("/api/sandbox/ui/screenshot", methods=["POST"])
def sandbox_ui_screenshot():
    """Relay launcher screenshot to the web backend."""
    return _proxy_sandbox("/api/sandbox/ui/screenshot")


@app.route("/api/sandbox/ui/restart", methods=["POST"])
def sandbox_ui_restart():
    """Relay launcher restart to the web backend."""
    return _proxy_sandbox("/api/sandbox/ui/restart")


@app.route("/api/sandbox/stop_serve", methods=["POST"])
def sandbox_stop_serve():
    """Relay stop_serve to the web backend."""
    return _proxy_sandbox("/api/sandbox/stop_serve")


def _browser_launcher_url(container_id: str) -> str:
    """Browser-facing noVNC launcher URL for this request's origin.

    Direct LAN access reaches the web backend on :5000, but behind the
    public TLS proxy only :5001 is open (and browsers block https→http
    mixed content) - so a forwarded-https request gets the same public
    origin and relies on the proxy mapping /ui/launcher/* + /serve/*
    through to the backend.
    """
    host = (request.host or "").split(":")[0] or "localhost"
    if (request.headers.get("X-Forwarded-Proto", "") or "").split(",")[0].strip().lower() == "https":
        return f"https://{host}/ui/launcher/{container_id}?embed=1"
    return f"http://{host}:5000/ui/launcher/{container_id}?embed=1"


@app.route("/game/<slug>/screenshot.png", methods=["GET"])
def serve_game_screenshot(slug):
    d = _game_dir(slug)
    if d is None or not (d / "screenshot.png").exists():
        return jsonify({"error": "screenshot not found"}), 404
    return send_file(d / "screenshot.png", mimetype="image/png")


@app.route("/api/games", methods=["GET"])
def api_games():
    category = request.args.get("category") or None
    sort = request.args.get("sort") or None
    return jsonify({"success": True, "games": list_games(category=category, sort=sort)})


@app.route("/api/games/<slug>", methods=["GET"])
def api_game(slug):
    card = _game_card(slug)
    if card is None or not _is_playable(slug):
        return jsonify({"success": False, "error": "game not found"}), 404
    d = _game_dir(slug)
    card["scores"] = _read_json(d / "scores.json", {}).get("scores", [])
    card["prompt"] = _read_json(d / "meta.json", {}).get("prompt", "")
    return jsonify({"success": True, "game": card})


def _store_score(
    d: Path, initials: str, score: int, capture_id: str | None = None, player_id: str | None = None
) -> dict:
    stamp = time.strftime("%Y-%m-%dT%H:%M:%S")
    with _lock, open(d / ".scores.lock", "a", encoding="utf-8") as score_lock:
        fcntl.flock(score_lock, fcntl.LOCK_EX)
        data = _read_json(d / "scores.json", {})
        scores = data.get("scores", []) if isinstance(data.get("scores"), list) else []
        captures = data.get("captures", [])
        if not isinstance(captures, list):
            captures = []
        bests = data.get("bests")
        if not isinstance(bests, dict):
            bests = _read_json(d / "bests.json", {})
        if capture_id is not None and capture_id in captures:
            if _read_json(d / "bests.json", {}) != bests:
                _write_json(d / "bests.json", bests)
            return {
                "scores": scores,
                "status": "unchanged",
                "duplicate": True,
                "new_unlocks": [],
                "personal_best": False,
                "pioneer": False,
                "dethroned": [],
                "previous_best": None,
            }
        prior_scores = [s for s in scores if isinstance(s, dict)]
        player_id = (player_id or "").strip()[:64] or None
        collection = _collection_of(d.name)
        before = unlocked_ids(player_stats(initials, player_id, collection))
        pioneer = not scores
        if player_id:
            for existing in scores:
                if isinstance(existing, dict) and str(existing.get("player_id") or "") == player_id:
                    existing["initials"] = initials
        score_entry = {"initials": initials, "score": score, "at": stamp}
        if player_id:
            score_entry["player_id"] = player_id
        desc = _higher_is_better(d)
        scores.append(score_entry)
        scores.sort(key=lambda s: int(s.get("score", 0) or 0), reverse=desc)
        scores = scores[:MAX_SCORES]
        if not isinstance(bests.get("players"), dict):
            bests = {"submits": 0, "first_by": None, "players": {}}
        bests["submits"] = int(bests.get("submits", 0) or 0) + 1
        if pioneer and not bests.get("first_by"):
            bests["first_by"] = initials
        by_id = bests.get("players_by_id") if isinstance(bests.get("players_by_id"), dict) else {}
        durable = by_id.get(player_id) if player_id else None
        entry = dict(durable) if isinstance(durable, dict) else dict(bests["players"].get(initials, {}))
        had_best = entry.get("best") is not None
        prev_best = int(entry.get("best", 0) or 0)
        if desc:
            personal_best = had_best and score > prev_best
            entry["best"] = max(prev_best, score) if had_best else score
        else:
            personal_best = had_best and score < prev_best
            entry["best"] = min(prev_best, score) if had_best else score
        entry["count"] = int(entry.get("count", 0) or 0) + 1
        entry["pbs"] = int(entry.get("pbs", 0) or 0) + (1 if personal_best else 0)
        entry["max_ever"] = max(int(entry.get("max_ever", 0) or 0), score)
        hour = _hour_of(stamp)
        if hour is not None and NIGHT_OWL_START <= hour < NIGHT_OWL_END:
            entry.setdefault("night_owl_at", stamp)
        entry.setdefault("first_at", stamp)
        if player_id:
            entry["player_id"] = player_id
        bests["players"][initials] = entry
        if player_id:
            if not isinstance(bests.get("players_by_id"), dict):
                bests["players_by_id"] = {}
            bests["players_by_id"][player_id] = {**entry, "initials": initials}
        if capture_id is not None:
            captures.append(capture_id)
        _write_json(d / "scores.json", {**data, "scores": scores, "bests": bests, "captures": captures})
        _write_json(d / "bests.json", bests)
        after_stats = player_stats(initials, player_id, collection)
    new_unlocks = [a for a in after_stats["achievements"] if a["unlocked"] and a["id"] not in before]
    rank = _player_rank(scores, initials, player_id)
    dethroned = _dethroned_from_boards(prior_scores, scores, desc)
    result = {
        "scores": scores,
        "rank": rank,
        "made_board": rank is not None,
        "personal_best": personal_best,
        "pioneer": pioneer,
        "new_unlocks": new_unlocks,
        "player_url": f"/player/{initials}",
        "duplicate": False,
        "dethroned": dethroned,
        # The submitter's best score before this one landed (None when they had none).
        "previous_best": prev_best if had_best else None,
    }
    _emit_score_notification(d, initials, score, result)
    return result


def _sync_score_from_container(container_id: str) -> dict | None:
    """Read the latest run score from a running UI sandbox container.

    Tries multiple files in order (first hit wins):
    1. /tmp/alpaca_score.json - canonical per benchmark prompt,
       format {initials, score}
    2. /tmp/high_scores.json - some games write only this
       (array of {name, score}); we use the latest entry.

    Returns the parsed score dict, None if nothing exists yet,
    or {"error": ...} on failure.
    """
    candidates = [
        ("/tmp/alpaca_score.json", "initials", "score"),
        ("/tmp/high_scores.json", "name", "score"),
    ]
    for path, name_key, score_key in candidates:
        script = (
            "import hashlib,json,os\n"
            "try:\n"
            f" with open({path!r}, 'rb') as f:\n"
            "  before = os.fstat(f.fileno())\n"
            "  raw = f.read(1048577)\n"
            "  after = os.fstat(f.fileno())\n"
            f" current = os.stat({path!r})\n"
            " revision = lambda s: [s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns]\n"
            " if revision(before) == revision(after) == revision(current) and len(raw) <= 1048576:\n"
            "  print(json.dumps({'data': json.loads(raw), 'revision': revision(after), "
            "'digest': hashlib.sha256(raw).hexdigest()}))\n"
            "except (OSError,ValueError):\n"
            " pass\n"
        )
        payload = json.dumps({"container_id": container_id, "command": f"python3 -c {shlex.quote(script)}"}).encode(
            "utf-8"
        )
        req = urllib.request.Request(
            f"{WEB_BASE}/api/sandbox/ui/exec", data=payload, headers={"Content-Type": "application/json"}
        )
        try:
            with urllib.request.urlopen(req, timeout=15) as resp:
                res = json.loads(resp.read().decode("utf-8"))
        except Exception as e:
            return {"error": f"score read failed: {str(e)[:200]}"}
        if not isinstance(res, dict):
            return {"error": "invalid score read response"}
        if res.get("error"):
            return {"error": res["error"]}
        if res.get("exit_code") not in (None, 0):
            return {"error": "score reader failed"}
        raw = (res.get("output") or "").strip()
        if not raw or raw == "":
            continue
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            continue
        revision = None
        digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()
        if isinstance(data, dict) and "data" in data and "revision" in data:
            revision = data["revision"]
            digest = data.get("digest", digest)
            data = data["data"]
        if isinstance(data, list) and data:
            data = data[-1]
        if isinstance(data, dict) and name_key in data and score_key in data:
            return {
                "initials": data[name_key],
                "score": data[score_key],
                "source": path,
                "revision": revision,
                "digest": digest,
            }
    return None


def _capture_container_score(d: Path, container_id: str, *, store: bool = True) -> tuple[dict, int]:
    score_data = _sync_score_from_container(container_id)
    if score_data is None:
        return {"success": True, "status": "no score yet"}, 200
    if "error" in score_data:
        return {"success": False, "error": score_data["error"]}, 502
    initials = _clean_initials(score_data.get("initials")) or "YOU"
    try:
        score = int(score_data.get("score", 0))
    except (TypeError, ValueError, OverflowError):
        return {"success": False, "error": "score must be an integer"}, 400
    if score < 0 or score > 999_999_999:
        return {"success": False, "error": "score out of range"}, 400
    identity = [
        container_id,
        score_data.get("source", "/tmp/alpaca_score.json"),
        score_data.get("revision"),
        score_data.get("digest"),
        initials,
        score,
    ]
    capture_id = hashlib.sha256(json.dumps(identity, sort_keys=True).encode("utf-8")).hexdigest()
    if not store:
        return {
            "success": True,
            "status": "captured",
            "initials": initials,
            "score": score,
            "capture_id": capture_id,
            "auto": True,
        }, 200
    try:
        stored = _store_score(d, initials, score, capture_id=capture_id)
    except OSError as e:
        return {"success": False, "error": f"score store failed: {str(e)[:200]}"}, 502
    return {"success": True, "initials": initials, "score": score, **stored, "auto": True}, 200


@app.route("/api/games/<slug>/sync_score", methods=["POST"])
def api_sync_score(slug):
    """Pick up a score auto-written by the sandbox game.

    Code-kind games write {initials, score} to /tmp/alpaca_score.json
    (working dir of the sandbox container) when a run finishes. This
    endpoint reads that file via the web backend (which owns the
    container), stores the score through the same ledger as manual
    submission, and reports rank + achievements. Returns a marker when
    no score file exists yet so the client can keep polling.
    """
    d = _game_dir(slug)
    if d is None or _playable_file(d) is None:
        return jsonify({"success": False, "error": "game not found"}), 404
    data = request.get_json(silent=True) or {}
    container_id = data.get("container_id")
    if not container_id:
        return jsonify({"success": False, "error": "No container_id provided"}), 400
    preview = bool(data.get("preview"))
    result, status = _capture_container_score(d, container_id, store=not preview)
    return jsonify(result), status


@app.route("/api/games/<slug>/scores", methods=["POST"])
def api_submit_score(slug):
    d = _game_dir(slug)
    if d is None or _playable_file(d) is None:
        return jsonify({"success": False, "error": "game not found"}), 404
    body = request.get_json(force=True, silent=True) or {}
    initials = _clean_initials(body.get("initials")) or "YOU"
    player_id = str(body.get("player_id") or "").strip()[:64] or None
    capture_id = str(body.get("capture_id") or "").strip()[:128] or None
    if player_id and not capture_id:
        return jsonify({"success": False, "error": "a captured score is required"}), 400
    try:
        score = int(body.get("score", 0))
    except (TypeError, ValueError):
        return jsonify({"success": False, "error": "score must be an integer"}), 400
    if score < 0 or score > 999_999_999:
        return jsonify({"success": False, "error": "score out of range"}), 400
    return jsonify(
        {"success": True, **_store_score(d, initials, score, capture_id=capture_id, player_id=player_id)}
    )


@app.route("/api/games/<slug>/rate", methods=["POST"])
def api_rate(slug):
    d = _game_dir(slug)
    if d is None or _playable_file(d) is None:
        return jsonify({"success": False, "error": "game not found"}), 404
    body = request.get_json(force=True, silent=True) or {}
    try:
        stars = int(body.get("stars", 0))
    except (TypeError, ValueError):
        return jsonify({"success": False, "error": "stars must be 1-5"}), 400
    if stars < 1 or stars > 5:
        return jsonify({"success": False, "error": "stars must be 1-5"}), 400
    voter = _clean_initials(body.get("initials")) or None
    before = unlocked_ids(player_stats(voter)) if voter else set()
    with _lock:
        data = _read_json(d / "ratings.json", {})
        votes = data.get("votes", []) if isinstance(data.get("votes"), list) else []
        votes.append(
            {
                "stars": stars,
                "at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "ip": request.remote_addr,
                **({"by": voter} if voter else {}),
            }
        )
        _write_json(d / "ratings.json", {"votes": votes})
    new_unlocks: list = []
    player_url: str | None = None
    if voter:
        after = player_stats(voter)
        new_unlocks = [a for a in after["achievements"] if a["unlocked"] and a["id"] not in before]
        player_url = f"/player/{voter}"
    return jsonify(
        {"success": True, "rating": _rating_stats(d), "new_unlocks": new_unlocks, "player_url": player_url}
    )


@app.route("/player/<initials>", methods=["GET"])
def player_page(initials):
    clean = _clean_initials(initials)
    if not clean:
        return render_template("index.html", games=list_games(), error="Pick a 3-letter callsign."), 404
    collection = _collection(request.args.get("collection"))
    stats = player_stats(clean, collection=collection)
    return render_template("player.html", stats=stats, collection=collection)


@app.route("/api/players/<initials>", methods=["GET"])
def api_player(initials):
    clean = _clean_initials(initials)
    if not clean:
        return jsonify({"success": False, "error": "invalid callsign"}), 404
    player_id = (request.args.get("player_id") or "").strip()[:64] or None
    collection = _collection(request.args.get("collection"))
    return jsonify({"success": True, "player": player_stats(clean, player_id, collection)})


@app.route("/players", methods=["GET"])
def players_page():
    collection = _collection(request.args.get("collection"))
    return render_template("players.html", players=list_players(collection), collection=collection)


@app.route("/api/players", methods=["GET"])
def api_players():
    q = (request.args.get("q") or "").strip().lower()
    collection = _collection(request.args.get("collection"))
    players = [p for p in list_players(collection) if not q or q in p["initials"].lower()]
    return jsonify({"success": True, "players": players, "count": len(players)})


@app.route("/api/highscores", methods=["GET"])
def api_highscores():
    """Family high-score table: player standings plus each game's top scores."""
    if not GAMES_DIR.exists():
        return jsonify({"success": True, "players": [], "games": []})
    collection = _collection(request.args.get("collection"))
    curated = _collection_slugs(collection)
    identities: dict[str, str] = {}
    games = []
    for child in sorted(GAMES_DIR.iterdir()):
        if not child.is_dir() or child.name not in curated or _playable_file(child) is None:
            continue
        meta = _read_json(child / "meta.json", {})
        score_state = _read_json(child / "scores.json", {})
        scores = score_state.get("scores", [])
        bests = score_state.get("bests")
        if not isinstance(bests, dict):
            bests = _read_json(child / "bests.json", {})
        players = bests.get("players", {}) if isinstance(bests.get("players"), dict) else {}
        by_id = bests.get("players_by_id", {}) if isinstance(bests.get("players_by_id"), dict) else {}
        for player_id, entry in by_id.items():
            if isinstance(entry, dict):
                identities.setdefault(str(player_id), str(entry.get("initials") or player_id).upper())
        for initials, entry in players.items():
            if not isinstance(entry, dict):
                continue
            key = str(entry.get("player_id") or initials)
            identities.setdefault(key, str(initials).upper())
        games.append(
            {
                "slug": child.name,
                "title": meta.get("title") or child.name,
                "scores": scores[:5],
            }
        )
    rows = []
    for key, initials in identities.items():
        stats = player_stats(initials, key if key != initials else None, collection)
        rows.append(
            {
                "player_id": key if key != initials else None,
                "initials": stats.get("initials") or initials,
                "best_score": stats.get("best_score", 0),
                "total_games": stats.get("total_games", 0),
                "games_scored": stats.get("games_scored", 0),
                "submits": stats.get("submits", 0),
                "crowns": stats.get("crowns", 0),
                "podiums": stats.get("podiums", 0),
            }
        )
    rows.sort(key=lambda r: (-r["crowns"], -r["podiums"], -r["games_scored"], -r["best_score"], r["initials"]))
    return jsonify({"success": True, "players": rows, "games": games})


@app.route("/api/notifications/prefs", methods=["GET", "POST"])
def api_notification_prefs():
    """Household notification preferences for the encouraging score notifications.

    ``enabled`` is the master switch; ``game_toast`` / ``high_score_toast`` /
    ``multiplayer_encourage`` are the per-event-kind switches; ``games`` is a
    per-game mute override (slug -> bool, or slug -> {enabled}); ``schedule`` is
    the household family-game play-time window (``enabled`` + ``time`` HH:MM).

    A GET returns the stored prefs, a POST saves (and returns) them.
    """
    if request.method == "POST":
        body = request.get_json(force=True, silent=True) or {}
        prefs = _save_notification_prefs(body)
        return jsonify({"success": True, "prefs": prefs})
    return jsonify({"success": True, "prefs": _notification_prefs()})


@app.route("/api/notifications/events", methods=["GET"])
def api_notification_events():
    """Recent encouraging notifications (deep-link straight to the game page).

    Polling this route is also what fires the scheduled family-game nudge, once
    per scheduled minute.
    """
    limit = request.args.get("limit", type=int)
    _maybe_family_game_time()
    return jsonify({"success": True, "events": _notification_events(limit if limit and limit > 0 else NOTIFICATION_EVENT_LIMIT)})


@app.route("/api/family/games", methods=["GET"])
def api_family_games():
    """Every Family Games title with its lifecycle state, rating and plays.

    Unfiltered on purpose: Jarvis decides what each viewer may see (players
    get published, well-rated games; admins see everything), so the arcade
    does not need to know who is asking.
    """
    cards = [card for slug in sorted(family.all_slugs()) if (card := _game_card(slug))]
    return jsonify({"success": True, "games": cards, "states": list(family.STATES)})


def _admin_ok() -> bool:
    return bool(ADMIN_TOKEN) and request.headers.get("X-Arcade-Token") == ADMIN_TOKEN


@app.route("/api/admin/family/<slug>/state", methods=["POST"])
def api_family_state(slug):
    """Move a Family game between testing, published and unpublished.

    Needs ARCADE_ADMIN_TOKEN; Jarvis forwards it only for a family admin.
    """
    if not ADMIN_TOKEN:
        return jsonify({"success": False, "error": "ARCADE_ADMIN_TOKEN is not configured on the arcade"}), 503
    if not _admin_ok():
        return jsonify({"success": False, "error": "unauthorized"}), 401
    body = request.get_json(silent=True) or {}
    try:
        result = family.set_state(slug, str(body.get("state") or ""), by=body.get("by"))
    except LookupError:
        return jsonify({"success": False, "error": "family game not found"}), 404
    except ValueError as exc:
        return jsonify({"success": False, "error": str(exc)}), 400
    return jsonify({"success": True, **result, "game": _game_card(slug)})


@app.route("/api/admin/games/<slug>", methods=["DELETE"])
def api_unpublish(slug):
    if not ADMIN_TOKEN or request.headers.get("X-Arcade-Token") != ADMIN_TOKEN:
        return jsonify({"success": False, "error": "unauthorized"}), 401
    d = _game_dir(slug)
    if d is None or not d.exists():
        return jsonify({"success": False, "error": "game not found"}), 404
    import shutil

    shutil.rmtree(d, ignore_errors=True)
    return jsonify({"success": True, "removed": slug})


# --- Checkers: the two-player board game ---
#
# Server-authoritative so both phones agree on the board and a move can never
# be faked. Rooms live in memory (like party rooms) and expire on their own.


def _checkers_room(room: dict) -> dict:
    """Add the invite link + QR path so a friend can join from another phone.

    Reuses Parable Party's canonical address (`_public_base_url`) and its
    join-by-QR pattern, so a shared link or a scanned code lands the friend on
    the same lobby either way.
    """
    code = room.get("code")
    return {
        **room,
        "invite_url": f"{_public_base_url()}/play/family-checkers#room={code}",
        "qr_url": f"/api/checkers/rooms/{code}/join.svg",
    }


@app.route("/api/checkers/rooms", methods=["GET", "POST"])
def api_checkers_rooms():
    """List open rooms (GET) or create / join / quick-match one (POST)."""
    if request.method == "GET":
        return jsonify({"success": True, "rooms": _rooms_for_asker(checkers.list_open_rooms())})
    body = request.get_json(silent=True) or {}
    mode = str(body.get("mode") or "friend").strip().lower()
    name, initials = body.get("name"), body.get("initials")
    player_id, code = body.get("player_id"), body.get("code")
    # A device marker (client-generated id, never returned in a snapshot) so the
    # server can tell that two seats belong to the same phone and not pair it
    # with itself.
    device_id = body.get("device_id")
    try:
        if code:
            out = checkers.join_room(code, name=name, initials=initials, player_id=player_id, device_id=device_id,
                                     take_seat=body.get("take_seat"))
        elif mode == "quick" and not visitors.at_home(request):
            # Quick match seats you with whoever waits: at home that is family, on the internet a stranger.
            return jsonify({"success": False, "error": "Quick match works at home. Invite a friend with a link instead."}), 403
        elif mode == "quick":
            out = checkers.quick_match(name=name, initials=initials, player_id=player_id, device_id=device_id)
        else:
            out = checkers.create_room(
                mode=mode if mode in ("ai", "two") else "friend",
                name=name,
                initials=initials,
                player_id=player_id,
                device_id=device_id,
                ai_level=body.get("ai_level"),
            )
    except KeyError:
        return jsonify({"success": False, "error": "that game was not found"}), 404
    except PermissionError as exc:
        return jsonify({"success": False, "error": str(exc)}), 403
    except ValueError as exc:
        return _join_refused(exc)
    out["room"] = _checkers_room(out["room"])
    return jsonify({"success": True, **out})


@app.route("/api/checkers/rooms/<code>", methods=["GET"])
def api_checkers_room(code):
    room = checkers.get_room(code, request.args.get("player_id"), stage=request.args.get("stage") == "1")
    if room is None:
        return jsonify({"success": False, "error": "room not found"}), 404
    return jsonify({"success": True, "room": _checkers_room(room)})


@app.route("/api/checkers/rooms/<code>/move", methods=["POST"])
def api_checkers_move(code):
    body = request.get_json(silent=True) or {}
    try:
        out = checkers.submit_move(code, body.get("player_id"), body.get("path"))
    except KeyError:
        return jsonify({"success": False, "error": "room not found"}), 404
    except PermissionError as exc:
        return jsonify({"success": False, "error": str(exc)}), 403
    except ValueError as exc:
        return jsonify({"success": False, "error": str(exc)}), 400
    out["room"] = _checkers_room(out["room"])
    return jsonify({"success": True, **out})


@app.route("/api/checkers/rooms/<code>/ai", methods=["POST"])
def api_checkers_ai(code):
    body = request.get_json(silent=True) or {}
    try:
        out = checkers.add_ai(code, body.get("player_id"), ai_level=body.get("ai_level"))
    except KeyError:
        return jsonify({"success": False, "error": "room not found"}), 404
    except PermissionError as exc:
        return jsonify({"success": False, "error": str(exc)}), 403
    except ValueError as exc:
        return jsonify({"success": False, "error": str(exc)}), 400
    out["room"] = _checkers_room(out["room"])
    return jsonify({"success": True, **out})


@app.route("/api/checkers/rooms/<code>/reset", methods=["POST"])
def api_checkers_reset(code):
    body = request.get_json(silent=True) or {}
    try:
        out = checkers.reset_room(code, body.get("player_id"))
    except KeyError:
        return jsonify({"success": False, "error": "room not found"}), 404
    except PermissionError as exc:
        return jsonify({"success": False, "error": str(exc)}), 403
    out["room"] = _checkers_room(out["room"])
    return jsonify({"success": True, **out})


@app.route("/api/checkers/rooms/<code>/leave", methods=["POST"])
def api_checkers_leave(code):
    body = request.get_json(silent=True) or {}
    room = checkers.leave_room(code, body.get("player_id"))
    if room is None:
        return jsonify({"success": False, "error": "room not found"}), 404
    return jsonify({"success": True, "room": _checkers_room(room)})


@app.route("/api/checkers/rooms/<code>/join.svg", methods=["GET"])
def api_checkers_join_qr(code):
    """QR code pointing at the checkers room join page."""
    try:
        import segno
    except ImportError:
        return Response(status=404)
    url = f"{_public_base_url()}/play/family-checkers#room={checkers._clean_code(code)}"
    buf = io.BytesIO()
    segno.make(url, error="m").save(buf, kind="svg", scale=10, border=2, dark="#120a26", light="#ffffff", xmldecl=False)
    return Response(buf.getvalue(), mimetype="image/svg+xml", headers={"Cache-Control": "no-store"})


# Rate limiting for wrong TV key attempts: track per-room, 10 per minute max.
_tv_key_fails: dict[str, list[float]] = {}
_tv_key_lock = threading.Lock()


def _tv_key_rate_ok(code: str) -> bool:
    """Check if room code has too many wrong TV key attempts in the last minute."""
    clean = str(code).upper()
    now = time.time()
    with _tv_key_lock:
        attempts = _tv_key_fails.get(clean, [])
        # Remove attempts older than 60 seconds
        attempts = [t for t in attempts if now - t < 60.0]
        if len(attempts) >= 10:
            _tv_key_fails[clean] = attempts
            return False
        _tv_key_fails[clean] = attempts
        return True


def _tv_key_record_fail(code: str) -> None:
    """Record a wrong TV key attempt for rate limiting."""
    clean = str(code).upper()
    now = time.time()
    with _tv_key_lock:
        attempts = _tv_key_fails.get(clean, [])
        attempts.append(now)
        _tv_key_fails[clean] = attempts


@app.route("/api/checkers/rooms/<code>/end", methods=["POST"])
def api_checkers_room_end(code):
    """End a Checkers room for everyone: the host, an admin, or a TV holding the TV key."""
    body = request.get_json(silent=True) or {}
    tv_key = body.get("tv_key")
    try:
        checkers.end_room(code, tv_key=tv_key, player_id=body.get("player_id"),
                          admin=_admin_ok())
    except KeyError:
        return jsonify({"success": False, "error": "room not found"}), 404
    except PermissionError as exc:
        # Only rate-limit/count genuine TV-key mismatch attempts.
        if tv_key is not None:
            if not _tv_key_rate_ok(tv_key):
                return jsonify({"success": False, "error": "Too many wrong TV key attempts. Wait a minute."}), 429
            _tv_key_record_fail(tv_key)
        return jsonify({"success": False, "error": str(exc)}), 403
    return jsonify({"success": True, "ended": checkers._clean_code(code)})


# --- Jubilee!: the Bible-story property game ---
#
# Server-authoritative so every phone and the TV stage agree on the board.
# Rooms live in memory (like checkers) and expire on their own. The stage
# page is templates/jubilee_tv.html, served at /jubilee/tv[/<code>].

def _jubilee_room(room: dict) -> dict:
    """Add the invite link + QR path so a friend can open this room."""
    code = room.get("code")
    return {
        **room,
        "invite_url": f"{_public_base_url()}/play/family-jubilee#room={code}",
        "qr_url": f"/api/jubilee/rooms/{code}/join.svg",
    }

def _join_refused(exc: ValueError):
    """What went wrong; for a game that has begun also whose seat waits, so the phone can ask who it is."""
    if isinstance(exc, party.presence.SeatsTaken):
        return jsonify({"success": False, "error": str(exc), "begun": True, "away": exc.away}), 409
    return jsonify({"success": False, "error": str(exc)}), 400


def _jubilee_call(fn):
    """Run an action, map engine errors to HTTP, and dress up the room."""
    try:
        out = fn()
    except KeyError:
        return jsonify({"success": False, "error": "room not found"}), 404
    except PermissionError as exc:
        return jsonify({"success": False, "error": str(exc)}), 403
    except ValueError as exc:
        return _join_refused(exc)
    if "room" in out:
        out["room"] = _jubilee_room(out["room"])
    out.setdefault("success", True)
    return jsonify(out)

JUBILEE_RULE_FLAGS = ("jackpot", "double_go", "no_auction", "sword_drill", "feast", "jubilee_year", "kingdom_win")
_jubilee_client_errors: list[float] = []

@app.route("/api/jubilee/client_error", methods=["POST"])
def api_jubilee_client_error():
    """A phone's script error, written to the arcade log (a page that stops
    drawing is otherwise invisible from the server). Capped at 30 a minute."""
    now = time.time()
    _jubilee_client_errors[:] = [t for t in _jubilee_client_errors if now - t < 60]
    if len(_jubilee_client_errors) < 30:
        _jubilee_client_errors.append(now)
        body = request.get_json(silent=True) or {}
        msg = " | ".join(str(body.get(k) or "")[:400] for k in ("where", "message", "stack", "room", "ua"))
        print(f"[jubilee client error] {msg}", flush=True)
    return jsonify({"success": True})

@app.route("/jubilee/tv", methods=["GET"])
@app.route("/jubilee/tv/<code>", methods=["GET"])
def jubilee_tv_page(code: str = ""):
    """Big-screen stage for Jubilee!: runs on the TV, needs no remote."""
    clean_code = jubilee._clean_code(code) if code else ""
    html = (Path(__file__).parent / "templates" / "jubilee_tv.html").read_text(encoding="utf-8")
    html = html.replace("__ROOM_CODE__", clean_code)
    return Response(html, mimetype="text/html", headers={"Cache-Control": "no-store"})

@app.route("/join/jubilee/<code>", methods=["GET"])
def jubilee_join_page(code: str):
    """Where the TV's QR code points: straight into the room on a phone."""
    clean_code = jubilee._clean_code(code)
    return redirect(f"/play/family-jubilee?room={clean_code}#room={clean_code}", code=302)

@app.route("/api/jubilee/rooms", methods=["GET", "POST"])
def api_jubilee_rooms():
    if request.method == "GET":
        # ?live=1: lobby or mid-game rooms with someone present, newest first
        # (what a TV with no room of its own follows).
        if request.args.get("live") in ("1", "true"):
            return jsonify({"success": True, "rooms": _rooms_for_asker(jubilee.live_rooms())})
        return jsonify({"success": True, "rooms": _rooms_for_asker(jubilee.list_open_rooms())})
    body = request.get_json(silent=True) or {}
    payload = {
        "name": body.get("name"),
        "player_id": body.get("player_id"),
        "token": body.get("token"),
        "ruleset": body.get("ruleset"),
        "device_id": body.get("device_id"),
        "initials": body.get("initials"),
        "take_seat": body.get("take_seat"),
    }
    # Every room rule the lobby offers. The specials used to be dropped here, so
    # a room always got its rulebook's defaults whatever the lobby showed.
    for rule in JUBILEE_RULE_FLAGS:
        payload[rule] = body.get(rule)
    if "round_limit" in body:
        payload["round_limit"] = body.get("round_limit")
    code = body.get("code")
    return _jubilee_call(lambda: jubilee.join_room(code, payload) if code else jubilee.create_room(payload))

@app.route("/api/jubilee/rooms/<code>", methods=["GET"])
def api_jubilee_room(code):
    stage = request.args.get("stage") in ("1", "true")
    video = request.args.get("video") in ("1", "true")   # a streamed stage: no sound of its own
    room = jubilee.get_room(code, request.args.get("player_id"), stage=stage, video=video)
    if room is None:
        return jsonify({"success": False, "error": "room not found"}), 404
    return jsonify({"success": True, "room": _jubilee_room(room)})

@app.route("/api/jubilee/rooms/<code>/roll", methods=["POST"])
def api_jubilee_roll(code):
    body = request.get_json(silent=True) or {}
    return _jubilee_call(lambda: jubilee.roll(code, body.get("player_id")))

@app.route("/api/jubilee/rooms/<code>/jail_roll", methods=["POST"])
def api_jubilee_jail_roll(code):
    body = request.get_json(silent=True) or {}
    return _jubilee_call(lambda: jubilee.jail_roll(code, body.get("player_id")))

@app.route("/api/jubilee/rooms/<code>/jail_fine", methods=["POST"])
def api_jubilee_jail_fine(code):
    body = request.get_json(silent=True) or {}
    return _jubilee_call(lambda: jubilee.jail_fine(code, body.get("player_id")))

@app.route("/api/jubilee/rooms/<code>/jail_card", methods=["POST"])
def api_jubilee_jail_card(code):
    body = request.get_json(silent=True) or {}
    return _jubilee_call(lambda: jubilee.jail_card(code, body.get("player_id")))

@app.route("/api/jubilee/rooms/<code>/end_turn", methods=["POST"])
def api_jubilee_end_turn(code):
    body = request.get_json(silent=True) or {}
    return _jubilee_call(lambda: jubilee.end_turn(code, body.get("player_id")))


@app.route("/api/jubilee/rooms/<code>/end", methods=["POST"])
def api_jubilee_room_end(code):
    """End a Jubilee! room for everyone: the host, an admin, or a TV holding the TV key."""
    body = request.get_json(silent=True) or {}
    tv_key = body.get("tv_key")
    try:
        jubilee.end_room(code, tv_key=tv_key, player_id=body.get("player_id"),
                         admin=_admin_ok())
    except KeyError:
        return jsonify({"success": False, "error": "room not found"}), 404
    except PermissionError as exc:
        # Only rate-limit/count genuine TV-key mismatch attempts.
        if tv_key is not None:
            if not _tv_key_rate_ok(tv_key):
                return jsonify({"success": False, "error": "Too many wrong TV key attempts. Wait a minute."}), 429
            _tv_key_record_fail(tv_key)
        return jsonify({"success": False, "error": str(exc)}), 403
    return jsonify({"success": True, "ended": jubilee._clean_code(code)})


@app.route("/api/jubilee/rooms/<code>/join.svg", methods=["GET"])
def api_jubilee_join_qr(code):
    """QR code pointing at the jubilee room join page."""
    try:
        import segno
    except ImportError:
        return Response(status=404)
    url = f"{_public_base_url()}/play/family-jubilee#room={jubilee._clean_code(code)}"
    buf = io.BytesIO()
    segno.make(url, error="m").save(buf, kind="svg", scale=10, border=2, dark="#120a26", light="#ffffff", xmldecl=False)
    return Response(buf.getvalue(), mimetype="image/svg+xml", headers={"Cache-Control": "no-store"})

@app.route("/api/jubilee/rooms/<code>/buy", methods=["POST"])
def api_jubilee_buy(code):
    body = request.get_json(silent=True) or {}
    return _jubilee_call(lambda: jubilee.buy(code, body.get("player_id")))

@app.route("/api/jubilee/rooms/<code>/decline", methods=["POST"])
def api_jubilee_decline(code):
    body = request.get_json(silent=True) or {}
    return _jubilee_call(lambda: jubilee.decline(code, body.get("player_id")))

@app.route("/api/jubilee/rooms/<code>/auction_bid", methods=["POST"])
def api_jubilee_auction_bid(code):
    body = request.get_json(silent=True) or {}
    return _jubilee_call(lambda: jubilee.auction_bid(code, body.get("player_id"), body.get("amount")))

@app.route("/api/jubilee/rooms/<code>/auction_pass", methods=["POST"])
def api_jubilee_auction_pass(code):
    body = request.get_json(silent=True) or {}
    return _jubilee_call(lambda: jubilee.auction_pass(code, body.get("player_id")))

@app.route("/api/jubilee/rooms/<code>/tribute_choice", methods=["POST"])
def api_jubilee_tribute_choice(code):
    body = request.get_json(silent=True) or {}
    return _jubilee_call(lambda: jubilee.tribute_choice(code, body.get("player_id"), body.get("choice")))

@app.route("/api/jubilee/rooms/<code>/pay_debt", methods=["POST"])
def api_jubilee_pay_debt(code):
    body = request.get_json(silent=True) or {}
    return _jubilee_call(lambda: jubilee.pay_debt(code, body.get("player_id")))

@app.route("/api/jubilee/rooms/<code>/declare_bankruptcy", methods=["POST"])
def api_jubilee_declare_bankruptcy(code):
    body = request.get_json(silent=True) or {}
    return _jubilee_call(lambda: jubilee.declare_bankruptcy(code, body.get("player_id")))

@app.route("/api/jubilee/rooms/<code>/build", methods=["POST"])
def api_jubilee_build(code):
    body = request.get_json(silent=True) or {}
    return _jubilee_call(lambda: jubilee.build(code, body.get("player_id"), body.get("property_index"), body.get("count", 1)))

@app.route("/api/jubilee/rooms/<code>/sell_building", methods=["POST"])
def api_jubilee_sell_building(code):
    body = request.get_json(silent=True) or {}
    return _jubilee_call(lambda: jubilee.sell_building(code, body.get("player_id"), body.get("property_index"), body.get("count", 1)))

@app.route("/api/jubilee/rooms/<code>/mortgage", methods=["POST"])
def api_jubilee_mortgage(code):
    body = request.get_json(silent=True) or {}
    return _jubilee_call(lambda: jubilee.mortgage(code, body.get("player_id"), body.get("property_index")))

@app.route("/api/jubilee/rooms/<code>/unmortgage", methods=["POST"])
def api_jubilee_unmortgage(code):
    body = request.get_json(silent=True) or {}
    return _jubilee_call(lambda: jubilee.unmortgage(code, body.get("player_id"), body.get("property_index")))

@app.route("/api/jubilee/rooms/<code>/trade/propose", methods=["POST"])
def api_jubilee_trade_propose(code):
    body = request.get_json(silent=True) or {}
    return _jubilee_call(lambda: jubilee.trade_propose(code, body.get("player_id"), body.get("to_seat"), body.get("offer"), body.get("ask")))

@app.route("/api/jubilee/rooms/<code>/trade/accept", methods=["POST"])
def api_jubilee_trade_accept(code):
    body = request.get_json(silent=True) or {}
    return _jubilee_call(lambda: jubilee.trade_accept(code, body.get("player_id"), body.get("trade_id")))

@app.route("/api/jubilee/rooms/<code>/trade/reject", methods=["POST"])
def api_jubilee_trade_reject(code):
    body = request.get_json(silent=True) or {}
    return _jubilee_call(lambda: jubilee.trade_reject(code, body.get("player_id"), body.get("trade_id")))

@app.route("/api/jubilee/rooms/<code>/trade/cancel", methods=["POST"])
def api_jubilee_trade_cancel(code):
    body = request.get_json(silent=True) or {}
    return _jubilee_call(lambda: jubilee.trade_cancel(code, body.get("player_id"), body.get("trade_id")))

@app.route("/api/jubilee/rooms/<code>/start", methods=["POST"])
def api_jubilee_start(code):
    body = request.get_json(silent=True) or {}
    return _jubilee_call(lambda: jubilee.start_match(code, body.get("player_id")))

@app.route("/api/jubilee/rooms/<code>/settings", methods=["POST"])
def api_jubilee_settings(code):
    body = request.get_json(silent=True) or {}
    return _jubilee_call(lambda: jubilee.update_settings(code, body.get("player_id"), body))

@app.route("/api/jubilee/rooms/<code>/restart", methods=["POST"])
def api_jubilee_restart(code):
    body = request.get_json(silent=True) or {}
    return _jubilee_call(lambda: jubilee.restart_room(code, body.get("player_id")))

@app.route("/api/jubilee/rooms/<code>/leave", methods=["POST"])
def api_jubilee_leave(code):
    body = request.get_json(silent=True) or {}
    return _jubilee_call(lambda: jubilee.leave_room(code, body.get("player_id")))

@app.route("/api/jubilee/rooms/<code>/feast", methods=["POST"])
def api_jubilee_feast(code):
    body = request.get_json(silent=True) or {}
    return _jubilee_call(lambda: jubilee.feast(code, body.get("player_id"), body.get("property")))

@app.route("/api/jubilee/rooms/<code>/drill", methods=["POST"])
def api_jubilee_drill(code):
    body = request.get_json(silent=True) or {}
    return _jubilee_call(lambda: jubilee.drill_answer(code, body.get("player_id"), body.get("choice")))

@app.route("/api/jubilee/rooms/<code>/react", methods=["POST"])
def api_jubilee_react(code):
    body = request.get_json(silent=True) or {}
    return _jubilee_call(lambda: jubilee.react(code, body.get("player_id"), body.get("emoji")))

# --- Multiplayer Party Room API ("Parable Party") + TV Cast View ---


def _configured_public_url() -> str:
    """Configured public arcade address (ARCADE_PUBLIC_URL), or empty string."""
    return (os.getenv("ARCADE_PUBLIC_URL") or "").strip().rstrip("/")


def _public_base_url() -> str:
    """The arcade's address as the caller reached it (honouring a TLS proxy).

    TVs are sent the stage at this address, so it must be one a device on the
    LAN can open; ``ARCADE_PUBLIC_URL`` overrides it when the arcade sits behind
    a name the request does not carry.
    """
    configured = _configured_public_url()
    if configured:
        return configured
    proto = (request.headers.get("X-Forwarded-Proto", "") or "").split(",")[0].strip().lower()
    host = (request.headers.get("X-Forwarded-Host", "") or "").split(",")[0].strip() or request.host
    scheme = proto if proto in ("http", "https") else request.scheme
    return f"{scheme}://{host}".rstrip("/")


def _public_games_base_url() -> str:
    """Configured public games address for share metadata.

    Uses only the configured public address (same source as ARCADE_PUBLIC_URL).
    Never falls back to request headers, so a crafted Host cannot leak into
    share metadata. Returns empty string when not configured.
    """
    return _configured_public_url()


_OG_IMAGE_CACHE: dict[str, bytes] = {}


#: The lettering of the games themselves.
_OG_FONT = Path(__file__).parent / "static" / "fonts" / "baloo2-800.woff2"


def _draw_og_image(title: str, color_from: str, color_to: str):
    from PIL import Image, ImageDraw, ImageFont

    w, h = 1200, 630

    def parse_hex(color: str, default: tuple[int, int, int]) -> tuple[int, int, int]:
        c = (color or "").strip().lstrip("#")
        if len(c) == 6:
            try:
                return (int(c[0:2], 16), int(c[2:4], 16), int(c[4:6], 16))
            except ValueError:
                return default
        return default

    top = parse_hex(color_from, (74, 42, 138))
    bot = parse_hex(color_to, (26, 16, 56))
    img = Image.new("RGB", (w, h), top)
    draw = ImageDraw.Draw(img)
    for y in range(h):
        t = y / max(h - 1, 1)
        r = int(top[0] + (bot[0] - top[0]) * t)
        g = int(top[1] + (bot[1] - top[1]) * t)
        b = int(top[2] + (bot[2] - top[2]) * t)
        draw.line([(0, y), (w, y)], fill=(r, g, b))

    font_path = str(_OG_FONT)
    # Guard non-ASCII titles: if the font cannot render them, fall back to an
    # ASCII-safe form so image generation never crashes on odd titles.
    render_title = str(title or "Family Game")
    try:
        render_title.encode("latin-1")
    except UnicodeEncodeError:
        render_title = render_title.encode("ascii", "ignore").decode("ascii").strip() or "Family Game"

    font_size = 132
    max_width = w - 160
    size = font_size
    font = ImageFont.truetype(font_path, size)
    while size > 44:
        font = ImageFont.truetype(font_path, size)
        bbox = draw.textbbox((0, 0), render_title, font=font)
        if bbox[2] - bbox[0] <= max_width:
            break
        size -= 4
    else:
        font = ImageFont.truetype(font_path, size)

    bbox = draw.textbbox((0, 0), render_title, font=font)
    tw = bbox[2] - bbox[0]
    th = bbox[3] - bbox[1]
    x = (w - tw) / 2 - bbox[0]
    y = (h - th) / 2 - bbox[1] - 24
    draw.text((x + 4, y + 4), render_title, font=font, fill=(0, 0, 0))
    draw.text((x, y), render_title, font=font, fill=(255, 255, 255))

    label = "Play together" if render_title == "Family Games" else "Family Games"
    small = ImageFont.truetype(font_path, 38)
    lb = draw.textbbox((0, 0), label, font=small)
    lx = (w - (lb[2] - lb[0])) / 2 - lb[0]
    ly = y + bbox[3] + 34 - lb[1]
    draw.text((lx, ly), label, font=small, fill=(235, 228, 255))
    return img


def _family_og_image(name: str) -> bytes | None:
    cached = _OG_IMAGE_CACHE.get(name)
    if cached is not None:
        return cached
    meta_path = family.SOURCE_DIR / name / "meta.json"
    meta = _read_json(meta_path, {}) if meta_path.is_file() else {}
    if not meta:
        if name == "games":
            meta = {"title": "Family Games", "art": {"from": "#5b34b8", "to": "#140b30"}}
        else:
            return None
    title = str(meta.get("title") or name)
    art = meta.get("art") if isinstance(meta.get("art"), dict) else {}
    start = str(art.get("from") or "#4a2a8a")
    end = str(art.get("to") or "#1a1038")
    img = _draw_og_image(title, start, end)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    data = buf.getvalue()
    _OG_IMAGE_CACHE[name] = data
    return data


def _family_og(meta: dict, name: str, room_code: str = "") -> dict | None:
    """Build OG/Twitter head tags from a family game's own meta.json.

    One helper used by the family game page and the games start pages. Values
    are plain strings (templates HTML-escape them). When a room code is in the
    address the description is a generic invite that never names who is playing
    and is identical for an existing or a made-up code, so codes cannot be
    probed. The image URL is absolute, from the configured public games address
    (ARCADE_PUBLIC_URL), never from request headers. Returns None when no public
    address is configured, so a relative og:image is never emitted.
    """
    base = _public_games_base_url()
    if not base:
        logging.getLogger(__name__).warning("OG tags omitted: ARCADE_PUBLIC_URL is not configured")
        return None
    title = str(meta.get("title") or name)
    tagline = str(meta.get("tagline") or meta.get("description") or "A family game on Alpaca Arcade.")
    description = "Friends are waiting. Tap to join the game." if room_code else tagline
    image = f"{base}/og/family/{name}.png"
    return {
        "og:title": title,
        "og:description": description,
        "og:image": image,
        "og:image:width": "1200",
        "og:image:height": "630",
        "og:image:alt": f"{title} - family game",
        "twitter:card": "summary_large_image",
    }


@app.route("/tv", methods=["GET"])
@app.route("/tv/<code>", methods=["GET"])
def party_tv_page(code: str = ""):
    """Big-screen stage for Parable Party: runs on the TV, needs no remote.

    ``/tv/<CODE>`` follows one room; bare ``/tv`` follows whichever room is
    active, so a TV can simply be left on it.
    """
    clean_code = party._clean_code(code)
    html = (Path(__file__).parent / "templates" / "party_tv.html").read_text(encoding="utf-8")
    html = html.replace("__ROOM_CODE__", clean_code)
    return Response(html, mimetype="text/html", headers={"Cache-Control": "no-store"})


@app.route("/tv-home", methods=["GET"])
def tv_home_page():
    """TV home page meant to be left open on a TV.

    It shows every family game, chosen with the remote: a game for everybody opens
    a table with a code that brings phones straight into it, the others are played
    on the TV itself. As soon as a room of Parable Party or Jubilee
    is active it shows that game's TV page by itself in a full-screen frame, and
    goes back to waiting when the game ends. More than one active room: a list to
    choose from with the arrow keys and OK. It comes back by itself after the
    network was away. Sizes as in party_tv.html (rem from the largest 16:9 frame);
    plain JavaScript that a 2018 TV browser runs (no optional chaining, no :has).
    """
    html = (Path(__file__).parent / "templates" / "tv_home.html").read_text(encoding="utf-8")
    return Response(html, mimetype="text/html", headers={"Cache-Control": "no-store"})


@app.route("/api/tv-home/rooms", methods=["GET"])
def api_tv_home_rooms():
    """Return active rooms for the TV home page to poll."""
    rooms = []
    seen_codes = set()
    for tv in tv_games.GAMES.values():
        for r in tv.live():
            code = r.get("code", "")
            if code and code not in seen_codes:
                seen_codes.add(code)
                count = r["player_count"] if "player_count" in r else len(r.get("players") or [])
                rooms.append({"game": tv.key, "title": tv.title, "code": code, "player_count": count,
                              "stage": f"{tv.stage}{code}", "auto": tv.opens_itself(r)})
    return jsonify({"rooms": _rooms_for_asker(rooms), "join_url": _public_base_url()})


@app.route("/api/tv-home/games", methods=["GET"])
def api_tv_home_games():
    """The published family games that have a TV page."""
    cards = []
    for tv in tv_games.GAMES.values():
        card = _game_card(tv.slug) if family.state_of(tv.slug) == "published" else None
        if card is not None:
            cards.append({"game": tv.key, "slug": tv.slug, "title": tv.title, "tagline": card.get("tagline", ""), "about": tv.about,
                          "who": tv.who, "art": card.get("art"), "stage": tv.stage, "remote": tv.remote})
    return jsonify({"games": cards})


@app.route("/api/tv-home/tables", methods=["POST"])
def api_tv_home_open_table():
    """A TV wants to play: a code phones can join. The first one in opens the room.
    It needs nothing of the home network, so it works for a TV anywhere."""
    tv = _tv_game(str((request.get_json(silent=True) or {}).get("game") or ""))
    if not _tv_rate_ok("table", 30):
        return jsonify({"error": "Too many tries. Wait a minute."}), 429
    code, tv_key = party.presence.open_table(tv.slug, party.ROOM_WORDS)
    return jsonify({"code": code, "tv_key": tv_key, "game": tv.key, "join_url": tv.join_url(_public_base_url(), code),
                    "qr": f"/api/{tv.key}/rooms/{code}/join.svg", "qr_png": f"/api/{tv.key}/rooms/{code}/join.png"})


@app.route("/api/tv-home/tables/<code>", methods=["GET"])
def api_tv_home_table(code: str):
    """The TV still waits (this keeps the table). 404: no such table any more."""
    game = party.presence.table_game(code, seen=True)
    return (jsonify({"game": game}), 200) if game else (jsonify({"error": "no such table"}), 404)


@app.route("/api/tv-home/join.svg", methods=["GET"])
def api_tv_home_join_qr():
    """QR code pointing at this arcade, so a phone can scan and start a game."""
    try:
        import segno
    except ImportError:
        return Response(status=404)
    url = _public_base_url()
    buf = io.BytesIO()
    segno.make(url, error="m").save(buf, kind="svg", scale=10, border=2, dark="#120a26", light="#ffffff", xmldecl=False)
    return Response(buf.getvalue(), mimetype="image/svg+xml", headers={"Cache-Control": "no-store"})


@app.route("/join/<code>", methods=["GET"])
def party_join_page(code: str):
    """Where the TV's QR code points: straight into the room on a phone."""
    clean_code = party._clean_code(code)
    return redirect(f"/play/family-good-word?room={clean_code}#room={clean_code}", code=302)


@app.route("/api/rooms/live", methods=["GET"])
def api_rooms_live():
    """Every multiplayer room with someone at it right now, across games: the
    one list a phone widget or the family shelf shows as "playing now".

    Each game keeps its own rooms; this is the shared view of them (the start
    of the shared multiplayer registry). Codes and first names only.
    """
    rooms: list[dict] = []
    sources = (
        ("family-jubilee", "Jubilee!", "🎺", jubilee.live_rooms),
        ("family-checkers", "Checkers", "⛀", checkers.live_rooms),
    )
    for slug, title, emoji, lister in sources:
        try:
            for r in lister():
                rooms.append({"game": slug, "title": title, "emoji": emoji, **r})
        except Exception as exc:  # one game's trouble never hides the others
            print(f"[rooms/live] {slug}: {exc}", flush=True)
    try:
        for r in party.list_active_rooms():
            if r.get("player_count", 0) <= 0:
                continue
            rooms.append({
                "game": "party", "title": "Parable Party", "emoji": "🎉",
                "code": r["code"], "status": "lobby" if r.get("phase") == "lobby" else "playing",
                "players": r.get("players", []), "player_count": r.get("player_count", 0),
                "joinable": r.get("phase") == "lobby", "created_at": r.get("created_at"),
            })
    except Exception as exc:
        print(f"[rooms/live] party: {exc}", flush=True)
    return jsonify({"success": True, "rooms": _rooms_for_asker(rooms)})


@app.route("/api/party/rooms", methods=["GET", "POST"])
def api_party_rooms():
    if request.method == "GET":
        return jsonify({"success": True, "rooms": _rooms_for_asker(party.list_active_rooms())})
    body = request.get_json(silent=True) or {}
    try:
        out = party.create_or_join_room(
            code=body.get("code"),
            player_id=body.get("player_id"),
            name=body.get("name"),
            initials=body.get("initials"),
            spectator=bool(body.get("spectator")),
            create_if_missing=body.get("create_if_missing") is not False,
            voice=body.get("voice"),
            avatar=body.get("avatar"),
            take_seat=body.get("take_seat"),
            as_new=bool(body.get("as_new")),
            device_id=body.get("device_id"),
        )
    except ValueError as exc:
        return _join_refused(exc)
    except LookupError as exc:
        return jsonify({"success": False, "error": str(exc)}), 404
    except PermissionError as exc:
        return jsonify({"success": False, "error": str(exc)}), 403
    return jsonify({"success": True, **out})


@app.route("/api/party/rooms/<code>", methods=["GET"])
def api_party_room_state(code: str):
    viewer_id = (request.args.get("player_id") or "").strip()[:64] or None
    try:
        room = party.get_room_state(code, viewer_id=viewer_id, stage=request.args.get("stage") == "1",
                                    video=request.args.get("video") == "1", ready=request.args.get("ready"),
                                    rtt=request.args.get("rtt"), late=request.args.get("late"),
                                    sound=request.args.get("sound"))
    except LookupError as exc:
        return jsonify({"success": False, "error": str(exc)}), 404
    return jsonify({"success": True, "room": room})


@app.route("/api/party/rooms/<code>/join", methods=["POST"])
def api_party_room_join(code: str):
    body = request.get_json(silent=True) or {}
    try:
        out = party.create_or_join_room(
            code=code,
            player_id=body.get("player_id"),
            name=body.get("name"),
            initials=body.get("initials"),
            spectator=bool(body.get("spectator")),
            create_if_missing=bool(body.get("create_if_missing", True)),
            voice=body.get("voice"),
            avatar=body.get("avatar"),
            take_seat=body.get("take_seat"),
            as_new=bool(body.get("as_new")),
            device_id=body.get("device_id"),
        )
    except ValueError as exc:
        return _join_refused(exc)
    except LookupError as exc:
        return jsonify({"success": False, "error": str(exc)}), 404
    except PermissionError as exc:
        return jsonify({"success": False, "error": str(exc)}), 403
    return jsonify({"success": True, **out})


@app.route("/api/party/rooms/<code>/voice", methods=["POST"])
def api_party_room_voice(code: str):
    body = request.get_json(silent=True) or {}
    voice = str(body.get("voice") or party.DEFAULT_ANNOUNCER_VOICE).strip()
    try:
        room = party.set_room_voice(code, voice, player_id=body.get("player_id"))
    except LookupError as exc:
        return jsonify({"success": False, "error": str(exc)}), 404
    except PermissionError as exc:
        return jsonify({"success": False, "error": str(exc)}), 403
    return jsonify({"success": True, "room": room})


@app.route("/api/party/rooms/<code>/music", methods=["POST"])
def api_party_room_music(code: str):
    """Host only: ``{"player_id", "on"}`` turns the game-show music on or off."""
    body = request.get_json(silent=True) or {}
    try:
        room = party.set_room_music(code, bool(body.get("on")), player_id=body.get("player_id"))
    except LookupError as exc:
        return jsonify({"success": False, "error": str(exc)}), 404
    except PermissionError as exc:
        return jsonify({"success": False, "error": str(exc)}), 403
    return jsonify({"success": True, "room": room})


@app.route("/api/party/rooms/<code>/start", methods=["POST"])
def api_party_room_start(code: str):
    body = request.get_json(silent=True) or {}
    try:
        room = party.start_match(
            code, use_ai_prompt=bool(body.get("use_ai_prompt")), player_id=body.get("player_id"),
        )
    except LookupError as exc:
        return jsonify({"success": False, "error": str(exc)}), 404
    except PermissionError as exc:
        return jsonify({"success": False, "error": str(exc)}), 403
    return jsonify({"success": True, "room": room})


@app.route("/api/party/rooms/<code>/submit", methods=["POST"])
def api_party_room_submit(code: str):
    body = request.get_json(silent=True) or {}
    try:
        room = party.submit_answer(
            code,
            player_id=str(body.get("player_id") or ""),
            text=str(body.get("text") or ""),
            use_decoy=bool(body.get("use_decoy")),
        )
    except LookupError as exc:
        return jsonify({"success": False, "error": str(exc)}), 404
    except PermissionError as exc:
        return jsonify({"success": False, "error": str(exc)}), 403
    except ValueError as exc:
        return jsonify({"success": False, "error": str(exc)}), 400
    return jsonify({"success": True, "room": room})


@app.route("/api/party/rooms/<code>/vote", methods=["POST"])
def api_party_room_vote(code: str):
    body = request.get_json(silent=True) or {}
    try:
        room = party.submit_vote(
            code,
            player_id=str(body.get("player_id") or ""),
            option_id=str(body.get("option_id") or ""),
        )
    except LookupError as exc:
        return jsonify({"success": False, "error": str(exc)}), 404
    except PermissionError as exc:
        return jsonify({"success": False, "error": str(exc)}), 403
    except ValueError as exc:
        return jsonify({"success": False, "error": str(exc)}), 400
    return jsonify({"success": True, "room": room})


@app.route("/api/party/rooms/<code>/race", methods=["POST"])
def api_party_room_race(code: str):
    """A tap in a race round: ``{player_id, item, choice}`` (an index, or a list for a board)."""
    body = request.get_json(silent=True) or {}
    try:
        room = party.race_answer(code, str(body.get("player_id") or ""), body.get("item"), body.get("choice"))
    except LookupError:
        return jsonify({"success": False, "error": "No such room or player."}), 404
    except PermissionError as exc:
        return jsonify({"success": False, "error": str(exc)}), 403
    except ValueError as exc:
        return jsonify({"success": False, "error": str(exc)}), 400
    return jsonify({"success": True, "room": room})


@app.route("/api/party/rooms/<code>/next", methods=["POST"])
def api_party_room_next(code: str):
    body = request.get_json(silent=True) or {}
    try:
        expect = body.get("expect") if isinstance(body.get("expect"), dict) else None
        room = party.advance_phase(
            code, use_ai_prompt=bool(body.get("use_ai_prompt")), player_id=body.get("player_id"), expect=expect,
        )
    except LookupError as exc:
        return jsonify({"success": False, "error": str(exc)}), 404
    except PermissionError as exc:
        return jsonify({"success": False, "error": str(exc)}), 403
    return jsonify({"success": True, "room": room})


@app.route("/api/party/rooms/<code>/leave", methods=["POST"])
def api_party_room_leave(code: str):
    body = request.get_json(silent=True) or {}
    try:
        out = party.leave_room(code, player_id=str(body.get("player_id") or ""))
    except LookupError as exc:
        return jsonify({"success": False, "error": str(exc)}), 404
    except PermissionError as exc:
        return jsonify({"success": False, "error": str(exc)}), 403
    return jsonify({"success": True, **out})


@app.route("/api/party/rooms/<code>/end", methods=["POST"])
def api_party_room_end(code: str):
    """End a room for everyone: the host (``player_id``), an admin (``X-Arcade-Token``),
    or a TV holding the room's TV key (``tv_key``)."""
    body = request.get_json(silent=True) or {}
    tv_key = body.get("tv_key")
    try:
        party.end_room(code, player_id=body.get("player_id"), admin=_admin_ok(),
                       tv_key=tv_key)
    except LookupError as exc:
        return jsonify({"success": False, "error": str(exc)}), 404
    except PermissionError as exc:
        # Only rate-limit/count genuine TV-key mismatch attempts.
        if tv_key is not None:
            if not _tv_key_rate_ok(tv_key):
                return jsonify({"success": False, "error": "Too many wrong TV key attempts. Wait a minute."}), 429
            _tv_key_record_fail(tv_key)
        return jsonify({"success": False, "error": str(exc)}), 403
    return jsonify({"success": True, "ended": party._clean_code(code)})


@app.route("/api/party/rooms/<code>/stream_delay", methods=["POST"])
def api_party_room_stream_delay(code: str):
    """Host only: how many seconds the room's streamed TV picture lags (``{"player_id", "seconds"}``)."""
    body = request.get_json(silent=True) or {}
    try:
        seconds = party.set_stream_delay(code, float(body.get("seconds")), player_id=body.get("player_id"))
    except (TypeError, ValueError):
        return jsonify({"success": False, "error": "seconds must be a number"}), 400
    except LookupError as exc:
        return jsonify({"success": False, "error": str(exc)}), 404
    except PermissionError as exc:
        return jsonify({"success": False, "error": str(exc)}), 403
    return jsonify({"success": True, "stream_delay_s": seconds})


@app.route("/api/party/rooms/<code>/said", methods=["POST"])
def api_party_room_said(code: str):
    """The TV stage is ready for a screen, or has finished its line (``{"key", "event": "ready"|"end"}``)."""
    body = request.get_json(silent=True) or {}
    try:
        applied = party.stage_said(code, str(body.get("key") or ""), str(body.get("event") or "ready"))
    except ValueError as exc:
        return jsonify({"success": False, "error": str(exc)}), 400
    except LookupError as exc:
        return jsonify({"success": False, "error": str(exc)}), 404
    return jsonify({"success": True, "applied": applied})


@app.route("/api/party/music", methods=["GET"])
def api_party_music():
    """Which game-show cues are ready; composing the missing ones starts in the background."""
    party_music.ensure_background()
    return jsonify({"success": True, **party_music.manifest()})


@app.route("/api/party/music/<name>.wav", methods=["GET"])
def api_party_music_file(name: str):
    if name not in party_music.CUES or not party_music.cue_path(name).is_file():
        return jsonify({"success": False, "error": "not composed yet"}), 404
    resp = send_file(party_music.cue_path(name), mimetype="audio/wav", conditional=True)
    resp.headers["Cache-Control"] = "public, max-age=604800"
    return resp


@app.route("/api/admin/party/music/regenerate", methods=["POST"])
def api_party_music_regenerate():
    """Admin: compose cues again (``{"cues": [...]}``, default all)."""
    if not _admin_ok():
        return jsonify({"success": False, "error": "admin token required"}), 403
    names = [n for n in ((request.get_json(silent=True) or {}).get("cues") or []) if n in party_music.CUES]
    return jsonify({"success": True, "started": party_music.regenerate(names or None)})


@app.route("/api/party/voices", methods=["GET"])
def api_party_voices():
    return jsonify({"success": True, **party.list_tts_voices()})


@app.route("/api/party/tts", methods=["POST"])
def api_party_tts():
    body = request.get_json(silent=True) or {}
    text = str(body.get("text") or "").strip()[: party.TTS_MAX_CHARS]
    voice = str(body.get("voice") or party.DEFAULT_ANNOUNCER_VOICE).strip()
    clone = str(body.get("clone") or "").strip() or None
    clip = party.synthesize_show_line(text, voice=voice, clone=clone)
    wav = clip[1] if clip else None
    if not wav:
        return Response(status=204)
    return Response(wav, mimetype="audio/wav", headers={"Cache-Control": "public, max-age=3600"})


@app.route("/api/party/tts/<clip_id>.wav", methods=["GET"])
def api_party_tts_clip(clip_id: str):
    wav = party.get_cached_tts_wav(clip_id)
    if not wav:
        return Response(status=404)
    return Response(wav, mimetype="audio/wav", headers={"Cache-Control": "public, max-age=3600"})


# --- Who may use the household's TVs -----------------------------------------
#
# The arcade is on the public internet (games.sumemail.com). Listing the
# household's screens and putting a page on one used to need only a screen id
# and a room code; now it takes a player sitting in that room (their private
# player id, which only their own device holds), and each address is limited
# to a few tries a minute. Inside Jarvis the app casts through the gateway,
# which knows who is signed in.

_TV_LIMITS: dict[str, list[float]] = {}
_TV_LIMIT_LOCK = threading.Lock()
TV_LIST_PER_MINUTE = 20
TV_CAST_PER_MINUTE = 8


def _tv_rate_ok(kind: str, per_minute: int) -> bool:
    who = visitors.address(request) or "?"
    key = f"{kind}:{who}"
    now = time.time()
    with _TV_LIMIT_LOCK:
        hits = [t for t in _TV_LIMITS.get(key, []) if now - t < 60]
        if len(hits) >= per_minute:
            _TV_LIMITS[key] = hits
            return False
        hits.append(now)
        _TV_LIMITS[key] = hits
    return True


def _tv_player_ok(game: str, code: object, player_id: object) -> bool:
    """A real person sitting in a live room of this game."""
    pid = str(player_id or "")
    return bool(pid) and _tv_game(game).seated(code, pid)


def _tv_gate(game: str, code: object, player_id: object, kind: str, per_minute: int):
    """None when allowed, else the (response, status) to send back."""
    if not _tv_player_ok(game, code, player_id):
        return jsonify({"success": False, "tvs": [], "error": "Join the game on this device to use a TV."}), 403
    if not _tv_rate_ok(kind, per_minute):
        return jsonify({"success": False, "tvs": [], "error": "Too many TV requests. Wait a minute and try again."}), 429
    return None


def _tv_game(game: str) -> tv_games.TvGame:
    found = tv_games.GAMES.get(game)
    if found is None:
        abort(404)
    return found


@app.route("/api/<any(party, jubilee, checkers):game>/tvs", methods=["GET"])
def api_game_tvs(game: str):
    """Household screens that can show this game (discovered by SharedLLM's execution service)."""
    denied = _tv_gate(game, request.args.get("code"), request.args.get("player_id"), "list", TV_LIST_PER_MINUTE)
    if denied:
        return denied
    return jsonify(party.discover_screens(refresh=request.args.get("refresh") in ("1", "true")))


@app.route("/api/<any(party, jubilee, checkers):game>/cast", methods=["POST"])
def api_game_cast(game: str):
    """Put a room on a discovered screen (``{"screen_id", "room_code", "stop"?}``) or take it off.

    The page is always this arcade's own TV page of that game: a caller chooses the
    screen and the room, never the address a household TV is sent to.
    """
    tv = _tv_game(game)
    body = request.get_json(silent=True) or {}
    code = party._clean_code(body.get("room_code") or body.get("code"))
    denied = _tv_gate(game, code, body.get("player_id"), "cast", TV_CAST_PER_MINUTE)
    if denied:
        return denied

    # Mint a tv_key for the room if it doesn't have one (for "Show on a TV" flow).
    # The key is added only to the TV address, never to snapshots, room lists, join links, QR codes or logs.
    # Exposure note: the TV address carries the key as a query parameter, so it can
    # appear in the TV browser's history and in access logs; the key grants only the
    # right to end this one room and is minted once when the room is first shown on a TV,
    # which keeps that exposure short-lived and harmless. See docs/family_games.md ("Ending a game
    # from the TV").
    import secrets
    room_module = {"party": party, "jubilee": jubilee, "checkers": checkers}[game]
    with room_module._lock:
        room = room_module._rooms.get(code)
        if room and not room.get("tv_key"):
            room["tv_key"] = secrets.token_hex(16)

    url = tv.stage_url(_public_base_url(), code)
    # The TV reads the key from the query string (see the exposure note above).
    if room and room.get("tv_key"):
        url += "?tv_key=" + room["tv_key"]

    screen_id = str(body.get("screen_id") or body.get("entity_id") or "")
    stop = bool(body.get("stop"))
    res = party.show_stage_on_screen(screen_id, url, room_code=code, method=str(body.get("method") or ""), stop=stop,
                                     **({} if game == "party" else {"game": tv.slug}))
    res.setdefault("url", url)
    if code and screen_id and res.get("success"):
        # A TV shows one room: the one that had it before must not take the new one off when it ends.
        if stop:
            party.presence.release_screen(screen_id, game, code)
        else:
            party.presence.claim_screen(screen_id, game, code)
        tv.engine.remember_screen(code, None if stop else screen_id)
    return jsonify(res), (200 if res.get("success") or res.get("error") != "screen_id is required" else 400)


@app.after_request
def _tell_the_screens(resp):
    """After anybody's look at a room or move in it: if it differs now, every screen hears at once."""
    args = request.view_args or {}
    game = args.get("game") or next((g for g in tv_games.GAMES if request.path.startswith(f"/api/{g}/rooms/")), "")
    if args.get("code") and game in tv_games.GAMES and not request.path.endswith(("/changes", ".svg", ".png")):
        _room_revision(game, args["code"])
    return resp


def _room_revision(game: str, code: str) -> str:
    engine = tv_games.GAMES[game].engine
    clean = engine._clean_code(code)
    with engine._lock:
        return party.presence.note_change(game, clean, engine._rooms.get(clean))


@app.route("/api/<any(party, jubilee, checkers):game>/rooms/<code>/changes", methods=["GET"])
def api_game_changes(game: str, code: str):
    """Answers when the room is no longer what the caller saw (``since``), at the latest after 25 s."""
    since, rev = str(request.args.get("since") or ""), _room_revision(game, code)
    if since and rev == since:
        rev = party.presence.wait_for_change(game, tv_games.GAMES[game].engine._clean_code(code), since, 25.0)
    return jsonify({"rev": rev}), 200, {"Cache-Control": "no-store"}


def _join_code_image(game: str, code: str, kind: str):
    """The code to scan, straight into this room. PNG for screens that cannot draw SVG (Roku)."""
    try:
        import segno
    except ImportError:
        return Response(status=404)
    buf = io.BytesIO()
    looks = {"scale": 10, "border": 2, "dark": "#120a26", "light": "#ffffff"}
    segno.make(_tv_game(game).join_url(_public_base_url(), code), error="m").save(
        buf, kind=kind, **looks, **({"xmldecl": False} if kind == "svg" else {}))
    return Response(buf.getvalue(), mimetype="image/svg+xml" if kind == "svg" else "image/png",
                    headers={"Cache-Control": "no-store"})


@app.route("/api/<any(party, jubilee, checkers):game>/rooms/<code>/join.<any(svg, png):kind>", methods=["GET"])
def api_game_join_code(game: str, code: str, kind: str):
    clean = party._clean_code(code)
    return _join_code_image(game, clean, kind) if clean else Response(status=404)


@app.route("/checkers/tv/<code>", methods=["GET"])
def checkers_tv_page(code: str):
    """The Checkers board for a TV; with ?seat=1 somebody plays there with the remote."""
    html = (Path(__file__).parent / "templates" / "checkers_tv.html").read_text(encoding="utf-8")
    return Response(html.replace("__ROOM_CODE__", checkers._clean_code(code)), mimetype="text/html", headers={"Cache-Control": "no-store"})


@app.route("/join/checkers/<code>", methods=["GET"])
def checkers_join_page(code: str):
    clean_code = checkers._clean_code(code)
    return redirect(f"/play/family-checkers?room={clean_code}#room={clean_code}", code=302)


if __name__ == "__main__":
    GAMES_DIR.mkdir(parents=True, exist_ok=True)
    # Games in progress survive a restart (a deploy): load the rooms saved
    # before it, then keep saving them.
    _room_games = {"jubilee": (jubilee._rooms, jubilee._lock), "party": (party._rooms, party._lock),
                   "checkers": (checkers._rooms, checkers._lock)}
    for _game, (_rooms_dict, _lock_obj) in _room_games.items():
        print(f"rooms restored ({_game}):", party.presence.restore_rooms(str(ARCADE_DIR), _game, _rooms_dict, _lock_obj), flush=True)
    party.presence.start_room_saver(str(ARCADE_DIR), _room_games)
    # Install/update the built-in Family Games shipped with this image. Player
    # data is never touched, so a new game version keeps its scoreboard.
    print("family games:", json.dumps(family.sync()), flush=True)
    # Compose any missing game-show cues once, in the background.
    party_music.ensure_background(force=True)
    app.run(host="0.0.0.0", port=PORT, threaded=True)
