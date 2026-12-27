"""The family games that have a TV page: what the server needs to know about each.

One entry per game. The routes (find a TV, put a room on it, the code to scan, the TV home's
list) are written once in ``app.py`` and work for every entry, so another game joins by
adding a line here and a page built on ``static/tv_stage.js``.

How a page reaches a screen is not decided here: LG, Samsung, Android and Google TV open it
in the installed app or their browser, a Roku gets it as live video (SharedLLM's
``tv_stage.py``). A page may need nothing but this server's public address.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from types import ModuleType
from typing import Any

try:  # the container runs arcade/ as the script dir; tests import arcade.* from the repo root
    import checkers
    import jubilee
    import party
except ImportError:
    from arcade import checkers, jubilee, party


@dataclass(frozen=True)
class TvGame:
    key: str  #: in addresses: /api/<key>/...
    slug: str
    title: str
    who: str
    about: str
    stage: str  #: the TV page, followed by the room code
    join: str  #: where a phone goes, followed by the room code
    engine: ModuleType
    live: Callable[[], list[dict[str, Any]]]
    seat: Callable[[dict[str, Any], str], dict[str, Any] | None]  #: the player with this private id
    remote: bool = False  #: can be played with the TV's remote
    only_own: bool = False  #: a TV opens only rooms that were started on a TV by itself

    def stage_url(self, base: str, code: str) -> str:
        return f"{base.rstrip('/')}{self.stage}{code}".rstrip("/")

    def join_url(self, base: str, code: str) -> str:
        return f"{base.rstrip('/')}{self.join}{code}"

    def has_room(self, code: object) -> bool:
        with self.engine._lock:
            return self.engine._clean_code(code) in self.engine._rooms

    def seated(self, code: object, player_id: str) -> bool:
        """A real person sitting in a live room of this game."""
        with self.engine._lock:
            room = self.engine._rooms.get(self.engine._clean_code(code))
            player = self.seat(room, player_id) if room else None
            return bool(player) and not player.get("is_ai") and not player.get("is_bot")

    def opens_itself(self, room: dict[str, Any]) -> bool:
        return bool(room.get("on_tv")) or not self.only_own


def _jubilee_seat(room: dict[str, Any], pid: str) -> dict[str, Any] | None:
    at = jubilee._find_seat(room, pid)
    return None if at is None else room["players"][at]


def _checkers_seat(room: dict[str, Any], pid: str) -> dict[str, Any] | None:
    at = checkers._find_seat(room, pid)
    return None if at is None else room["seats"][at]


def _checkers_live() -> list[dict[str, Any]]:
    # Somebody practising against the computer on a phone is nobody else's screen.
    return [r for r in checkers.live_rooms() if r["on_tv"] or not r["ai"]]


GAMES: dict[str, TvGame] = {
    game.key: game
    for game in (
        TvGame("jubilee", "family-jubilee", "Jubilee!", "2 to 8 players", "The board, the dice and the cards are here. Your phone holds your money and land.",
               "/jubilee/tv/", "/join/jubilee/", jubilee, lambda: jubilee.live_rooms(), _jubilee_seat),
        TvGame("party", "family-good-word", "Parable Party", "1 to 8 players", "The questions and the host are here. Everybody answers on a phone.",
               "/tv/", "/join/", party, lambda: party.list_active_rooms(), lambda room, pid: (room.get("players") or {}).get(pid)),
        TvGame("checkers", "family-checkers", "Checkers", "1 or 2 players", "Play each other with your phones, or take on the computer with the remote.",
               "/checkers/tv/", "/join/checkers/", checkers, _checkers_live, _checkers_seat, remote=True, only_own=True),
    )
}
