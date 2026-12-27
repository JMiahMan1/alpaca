"""Curator page session chat: target resolution, session listing, and history
sanitisation for the backend chat slice (docs/MODEL_CURATOR.md section 17).

The Curator page never talks to OpenCode or PI directly and never sees
``CURATOR_TOKEN``: it lists the sessions the curator already knows about (job
sessions recorded in ``sessions``/``attempts``/``jobs`` and active operator
subscriptions), reads their redacted turn history through the harness client,
and sends messages as durable reminders that the existing notifier thread
delivers (section 16 primitives only; no parallel notification stack).

Scoping rules enforced here:

* Only session ids present in Curator state resolve: an unknown id is
  ``UnknownSessionError``, a malformed id is ``MalformedSessionIdError``, and
  an id matching several harnesses or working directories is
  ``AmbiguousSessionError`` (the caller must then name the harness).
* No arbitrary command or cwd ever comes from a request: the delivery cwd is
  resolved from the stored session directory, the subscription cwd, or the
  job worktree, in that order.
* Message history is sanitised before it leaves the service: reasoning parts
  and tool inputs/outputs are dropped, tool parts are reduced to name and
  status, and every text part is redacted with the API layer's secret
  patterns and truncated.
"""

from __future__ import annotations

import re
import threading
import time
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

from .api import _redact_line
from .harness import message_parts
from .store import MAX_REMINDER_TEXT_CHARS, Store

# Bounds for the chat surface. Text reuses the reminder bound so a chat
# message is always deliverable; the history limit mirrors OpenCode's own
# message-read cap. The rate limiter is a per-process sliding window (the
# service is a single process; SQLite is the state).
CHAT_MAX_MESSAGE_CHARS = MAX_REMINDER_TEXT_CHARS
CHAT_MAX_DESCRIPTION_CHARS = 200
CHAT_MAX_IDEMPOTENCY_KEY_CHARS = 200
CHAT_MESSAGES_LIMIT_DEFAULT = 40
CHAT_MESSAGES_LIMIT_MAX = 200
CHAT_PART_TEXT_MAX_CHARS = 4000
CHAT_RATE_MAX = 10
CHAT_RATE_WINDOW_S = 60.0
CHAT_LIST_LIMIT = 500

# A harness session id is alphanumeric with separators; anything else (a
# path, a query string, shell metacharacters) is rejected before it reaches
# a database lookup or a harness URL.
SESSION_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}$")


class ChatError(Exception):
    """A chat request the service refuses; ``status_code`` maps to HTTP."""

    status_code = 400


class MalformedSessionIdError(ChatError):
    status_code = 422


class UnknownSessionError(ChatError):
    status_code = 404


class AmbiguousSessionError(ChatError):
    status_code = 409


class NoWorkingDirectoryError(ChatError):
    """The session is known but no delivery directory can be resolved."""

    status_code = 409


@dataclass
class ChatTarget:
    """One resolved, chat-capable harness session."""

    harness: str
    session_id: str
    cwd: str
    job_id: str | None = None
    subscription_id: str | None = None
    label: str | None = None
    job_state: str | None = None
    job_kind: str | None = None
    sources: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "harness": self.harness,
            "session_id": self.session_id,
            "cwd": self.cwd,
            "job_id": self.job_id,
            "subscription_id": self.subscription_id,
            "label": self.label,
            "job_state": self.job_state,
            "job_kind": self.job_kind,
            "sources": list(self.sources),
        }


def validate_session_id(session_id: str) -> str:
    """A well-formed session id, or :class:`MalformedSessionIdError`."""
    value = str(session_id or "").strip()
    if not SESSION_ID_PATTERN.match(value):
        raise MalformedSessionIdError(
            "session_id must be 1 to 128 characters of letters, digits, '_', '.', ':' or '-' "
            "and must start with a letter or digit"
        )
    return value


def _job_session_rows(store: Store, session_id: str | None = None) -> list[dict[str, Any]]:
    """Rows from ``sessions`` joined to their attempt and job.

    With ``session_id`` the lookup is for that one session; without it every
    live (not deleted) job session is listed, most recently progressing first.
    """
    if session_id is not None:
        return store.fetchall(
            "SELECT s.harness AS harness, s.harness_session_id AS session_id,"
            " s.directory AS cwd, s.last_progress_at AS last_progress_at,"
            " a.job_id AS job_id, j.state AS job_state, j.kind AS job_kind, j.worktree AS worktree"
            " FROM sessions s"
            " JOIN attempts a ON a.id = s.attempt_id"
            " JOIN jobs j ON j.id = a.job_id"
            " WHERE s.harness_session_id = ? AND s.deleted_at IS NULL"
            " ORDER BY s.last_progress_at DESC LIMIT ?",
            (session_id, CHAT_LIST_LIMIT),
        )
    return store.fetchall(
        "SELECT s.harness AS harness, s.harness_session_id AS session_id,"
        " s.directory AS cwd, s.last_progress_at AS last_progress_at,"
        " a.job_id AS job_id, j.state AS job_state, j.kind AS job_kind, j.worktree AS worktree"
        " FROM sessions s"
        " JOIN attempts a ON a.id = s.attempt_id"
        " JOIN jobs j ON j.id = a.job_id"
        " WHERE s.deleted_at IS NULL"
        " ORDER BY s.last_progress_at DESC LIMIT ?",
        (CHAT_LIST_LIMIT,),
    )


def _subscription_rows(store: Store, session_id: str | None = None) -> list[dict[str, Any]]:
    """Active operator subscriptions, optionally for one session id."""
    if session_id is not None:
        return store.fetchall(
            "SELECT id AS subscription_id, harness, session_id, cwd, label, job_id"
            " FROM job_subscriptions"
            " WHERE session_id = ? AND status = 'active'"
            " ORDER BY created_at DESC LIMIT ?",
            (session_id, CHAT_LIST_LIMIT),
        )
    return store.fetchall(
        "SELECT id AS subscription_id, harness, session_id, cwd, label, job_id"
        " FROM job_subscriptions"
        " WHERE status = 'active'"
        " ORDER BY created_at DESC LIMIT ?",
        (CHAT_LIST_LIMIT,),
    )


def resolve_chat_target(
    store: Store, session_id: str, *, harness: str | None = None
) -> ChatTarget:
    """Resolve one session id to its chat target from Curator state.

    Matches are the job sessions (``sessions`` joined to attempts and jobs)
    and the active subscriptions with that session id. When ``harness`` is
    given, only that harness matches. An id matching nothing raises
    :class:`UnknownSessionError`; one matching several harnesses, or several
    working directories under one harness, raises
    :class:`AmbiguousSessionError` so the caller can name the harness.

    The delivery cwd is the recorded session directory, else the subscription
    cwd, else the job worktree: never a value from the request.
    """
    value = validate_session_id(session_id)
    wanted = str(harness or "").strip().lower() or None
    job_rows = _job_session_rows(store, value)
    sub_rows = _subscription_rows(store, value)
    if wanted is not None:
        job_rows = [row for row in job_rows if str(row.get("harness") or "") == wanted]
        sub_rows = [row for row in sub_rows if str(row.get("harness") or "") == wanted]
    if not job_rows and not sub_rows:
        raise UnknownSessionError(
            f"no chat session {value!r} is known to the curator"
            + (f" on harness {wanted!r}" if wanted else "")
            + "; list chat sessions with GET /api/chat/sessions"
        )

    harnesses = sorted({str(row.get("harness") or "") for row in job_rows + sub_rows})
    if len(harnesses) > 1:
        raise AmbiguousSessionError(
            f"session {value!r} matches several harnesses ({', '.join(harnesses)}); pass harness="
        )
    harness_name = harnesses[0]

    cwds = {
        str(row.get("cwd") or "").strip()
        for row in job_rows
        if str(row.get("cwd") or "").strip()
    }
    sub_cwds = {
        str(row.get("cwd") or "").strip()
        for row in sub_rows
        if str(row.get("cwd") or "").strip()
    }
    worktrees = {
        str(row.get("worktree") or "").strip()
        for row in job_rows
        if str(row.get("worktree") or "").strip()
    }
    distinct = cwds | sub_cwds
    if len(distinct) > 1:
        raise AmbiguousSessionError(
            f"session {value!r} matches several working directories"
            f" ({', '.join(sorted(distinct))}); it cannot be addressed unambiguously"
        )
    cwd = next(iter(distinct), None) or next(iter(worktrees), None)
    if not cwd:
        raise NoWorkingDirectoryError(
            f"session {value!r} has no known working directory; it cannot be delivered to"
        )

    job_row = job_rows[0] if job_rows else None
    sub_row = sub_rows[0] if sub_rows else None
    job_id = (job_row or {}).get("job_id") or (sub_row or {}).get("job_id") or None
    sources: list[str] = []
    if job_rows:
        sources.append("job")
    if sub_rows:
        sources.append("subscription")
    return ChatTarget(
        harness=harness_name,
        session_id=value,
        cwd=cwd,
        job_id=str(job_id) if job_id else None,
        subscription_id=str((sub_row or {}).get("subscription_id") or "") or None,
        label=str((sub_row or {}).get("label") or "") or None,
        job_state=str((job_row or {}).get("job_state") or "") or None,
        job_kind=str((job_row or {}).get("job_kind") or "") or None,
        sources=sources,
    )


def list_chat_sessions(
    store: Store, *, registered: Mapping[str, Any] | None = None
) -> list[dict[str, Any]]:
    """Every chat-capable session, job sessions merged with subscriptions.

    One entry per ``(harness, session_id)``: a session that is both a job
    session and an active subscription target appears once with both sources.
    ``can_chat`` is whether a harness client is registered for the session's
    harness in this service (a PI session accepts messages that the notifier
    parks as queued; it has no live injection yet).
    """
    entries: dict[tuple[str, str], dict[str, Any]] = {}
    for row in _job_session_rows(store):
        key = (str(row.get("harness") or ""), str(row.get("session_id") or ""))
        if not key[1]:
            continue
        cwd = str(row.get("cwd") or "").strip() or str(row.get("worktree") or "").strip()
        entries[key] = {
            "session_id": key[1],
            "harness": key[0],
            "cwd": cwd,
            "sources": ["job"],
            "job_id": str(row.get("job_id") or "") or None,
            "job_state": row.get("job_state"),
            "job_kind": row.get("job_kind"),
            "worktree": row.get("worktree"),
            "last_progress_at": row.get("last_progress_at"),
            "subscription_id": None,
            "label": None,
        }
    for row in _subscription_rows(store):
        key = (str(row.get("harness") or ""), str(row.get("session_id") or ""))
        if not key[1]:
            continue
        entry = entries.get(key)
        if entry is None:
            entry = {
                "session_id": key[1],
                "harness": key[0],
                "cwd": str(row.get("cwd") or "").strip(),
                "sources": [],
                "job_id": str(row.get("job_id") or "") or None,
                "job_state": None,
                "job_kind": None,
                "worktree": None,
                "last_progress_at": None,
                "subscription_id": None,
                "label": None,
            }
            entries[key] = entry
        if "subscription" not in entry["sources"]:
            entry["sources"].append("subscription")
        entry["subscription_id"] = str(row.get("subscription_id") or "") or entry["subscription_id"]
        entry["label"] = str(row.get("label") or "") or entry["label"]
        if not entry["cwd"]:
            entry["cwd"] = str(row.get("cwd") or "").strip()
        if not entry["job_id"]:
            entry["job_id"] = str(row.get("job_id") or "") or None
    rows = list(entries.values())
    for entry in rows:
        if registered is None:
            entry["can_chat"] = True
        else:
            entry["can_chat"] = entry["harness"] in registered
    rows.sort(key=lambda row: (str(row.get("last_progress_at") or ""), str(row["session_id"])), reverse=True)
    return rows


def _redact_text(text: str) -> str:
    """Secret patterns redacted line by line, then truncated to the part bound."""
    redacted = "\n".join(_redact_line(line) for line in text.splitlines())
    if len(redacted) > CHAT_PART_TEXT_MAX_CHARS:
        redacted = redacted[:CHAT_PART_TEXT_MAX_CHARS] + "..."
    return redacted


def sanitize_message(raw: Any) -> dict[str, Any] | None:
    """One harness message reduced to what a chat page may show.

    Text parts are redacted and truncated; tool parts are reduced to the tool
    name and status (their inputs and outputs can carry secrets and bulk);
    reasoning parts and every other part type are dropped. ``None`` for a
    non-dict input.
    """
    if not isinstance(raw, dict):
        return None
    message_id = str(raw.get("id") or "")
    role = str(raw.get("role") or "unknown")
    moment: dict[str, int] = {}
    raw_time = raw.get("time")
    if isinstance(raw_time, dict):
        for key in ("created", "completed"):
            value = raw_time.get(key)
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                moment[key] = int(value)
    parts_out: list[dict[str, Any]] = []
    for part in message_parts(raw):
        kind = str(part.get("type") or "")
        if kind == "text":
            parts_out.append({"type": "text", "text": _redact_text(str(part.get("text") or ""))})
        elif kind == "tool":
            state = part.get("state") if isinstance(part.get("state"), dict) else {}
            parts_out.append(
                {
                    "type": "tool",
                    "tool": str(part.get("tool") or part.get("name") or ""),
                    "status": str(state.get("status") or ""),
                }
            )
    message: dict[str, Any] = {"id": message_id, "role": role, "parts": parts_out}
    if moment:
        message["time"] = moment
    return message


def sanitize_messages(rows: Iterable[Any]) -> list[dict[str, Any]]:
    """Every message in order, sanitised; non-dict rows are skipped."""
    out = []
    for raw in rows or []:
        message = sanitize_message(raw)
        if message is not None:
            out.append(message)
    return out


class ChatRateLimiter:
    """A per-session sliding-window cap on chat messages (in-process).

    The service is a single process, so a lock-protected dict is the honest
    limiter; a restart clears it, which only relaxes the bound briefly.
    Denied attempts are not recorded: a rejected message never extends the
    window.
    """

    def __init__(
        self,
        max_messages: int = CHAT_RATE_MAX,
        window_s: float = CHAT_RATE_WINDOW_S,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.max_messages = max_messages
        self.window_s = window_s
        self.clock = clock
        self._hits: dict[str, list[float]] = {}
        self._lock = threading.Lock()

    def allow(self, key: str, now: float | None = None) -> bool:
        """Record one allowed message for ``key``; False when the window is full."""
        moment = float(now) if now is not None else self.clock()
        with self._lock:
            hits = [stamp for stamp in self._hits.get(key, ()) if moment - stamp < self.window_s]
            if len(hits) >= self.max_messages:
                self._hits[key] = hits
                return False
            hits.append(moment)
            self._hits[key] = hits
            return True

    def retry_after_s(self, key: str, now: float | None = None) -> float:
        """Seconds until the oldest hit in the window leaves it."""
        moment = float(now) if now is not None else self.clock()
        with self._lock:
            hits = [stamp for stamp in self._hits.get(key, ()) if moment - stamp < self.window_s]
            if not hits:
                return 0.0
            return max(0.0, round(self.window_s - (moment - min(hits)), 1))

    def reset(self) -> None:
        """Forget every window (test hook)."""
        with self._lock:
            self._hits.clear()
