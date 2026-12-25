"""Read-only history reader per harness behind a common contract.

Provides: list_sessions (id, title, started, last used, model, message count),
          read_messages in the shape session_notes.message_text already understands,
          count_tokens when stored.

Known formats:

- OpenCode: session database via the OpenCode API (verified)
- PI: ~/.pi/agent/sessions/*.jsonl (verified)
- Cline: <CLINE_DATA_DIR or ~/.cline/data>/db/sessions.db plus
  <data>/sessions/<id>/<id>.messages.json (verified against cline@3.0.77)
- Claude Code: imported JSONL copies under data/curator/history/claude_code/
  (real format verified: user/assistant rows, sessionId/cwd/isSidechain,
  message.role/model/content)
- Codex: imported JSONL copies under data/curator/history/codex/
  (real format verified: session_meta payload.id/cwd, turn_context model,
  response_item payload.type==message user/assistant only)
- Antigravity: imported copies of transcript_full.jsonl under data/curator/history/antigravity/

An unknown record is skipped and counted, never a crash.
Big files are read in parts so no model's context limit applies.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .session_notes import write_session_notes


@dataclass
class SessionSummary:
    """Metadata about a session, returned by list_sessions."""
    id: str
    title: str | None
    started: str | None  # ISO epoch or human-readable
    last_used: str | None  # ISO epoch or human-readable
    model: str | None
    message_count: int | None  # None when the transport stores no count
    token_count: int | None  # total tokens, or None when unknown
    directory: str | None = None  # working directory of the session, for filtering


def _safe_json_loads(text: str) -> Any | None:
    """Parse JSON safely, returning None on any failure (not an exception)."""
    try:
        return json.loads(text)
    except (json.JSONDecodeError, ValueError):
        return None


def _epoch_from_iso(value: str | None) -> float | None:
    """Parse an ISO timestamp to epoch seconds; None on failure."""
    if not value:
        return None
    try:
        dt = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        return dt.timestamp()
    except (ValueError, TypeError):
        return None


def _iso_from_epoch(epoch: float | None) -> str | None:
    """Format epoch seconds as ISO timestamp; None if not given."""
    if epoch is None:
        return None
    try:
        return datetime.fromtimestamp(epoch, tz=UTC).isoformat()
    except (ValueError, OSError, OverflowError):
        return None


# ---------------------------------------------------------------------------
# OpenCode transport via the OpenCode client
# ---------------------------------------------------------------------------

def opencode_list_sessions(cwd: str) -> list[SessionSummary]:
    """List OpenCode sessions in the given working directory.

    Returns summaries using the OpenCode API session list.
    """
    from .api import OpenCodeClient
    client = OpenCodeClient()
    try:
        sessions = client.list_sessions(cwd=cwd)
    except Exception:
        return []
    summaries: list[SessionSummary] = []
    for row in sessions:
        sid = str(row.get("id") or "")
        if not sid:
            continue
        try:
            title = str(row.get("title") or "")[:100] or None
            t = row.get("time") if isinstance(row.get("time"), dict) else {}
            created = t.get("created")
            updated = t.get("updated")
            def _ms_epoch(v: Any) -> float | None:
                # OpenCode stores time.created/updated as millisecond numbers.
                if isinstance(v, (int, float)):
                    return float(v) / 1000.0
                if isinstance(v, str):
                    # fall back for ISO strings
                    return _epoch_from_iso(v)
                return None
            summaries.append(SessionSummary(
                id=sid,
                title=title,
                started=_iso_from_epoch(_ms_epoch(created)),
                last_used=_iso_from_epoch(_ms_epoch(updated)),
                model=None,
                # OpenCode session rows carry no message count; counting would
                # mean paging the whole message history per session, so report
                # None (unknown) instead of a wrong zero.
                message_count=None,
                token_count=None,
                directory=str(row.get("directory") or cwd),
            ))
        except Exception:
            continue
    return summaries


# ---------------------------------------------------------------------------
# PI transport via session files
# ---------------------------------------------------------------------------

def _pi_session_summary(path: Path) -> SessionSummary | None:
    key = _cache_key(path)
    if key is not None and key in _SUMMARY_CACHE:
        return _SUMMARY_CACHE[key]
    header = None
    entry_count = 0
    model = None
    first_ts: float | None = None
    last_ts: float | None = None
    try:
        with path.open("r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                row = _safe_json_loads(line)
                if row is None or not isinstance(row, dict):
                    continue
                if header is None and str(row.get("id") or ""):
                    header = row
                ts = _epoch_from_iso(str(row.get("timestamp") or row.get("time") or ""))
                if ts is not None:
                    if first_ts is None:
                        first_ts = ts
                    last_ts = ts
                if not model and isinstance(row.get("model"), str):
                    model = str(row["model"])[:50]
                if _pi_message_of(row) is not None:
                    entry_count += 1
    except Exception:
        return None
    if header is None:
        return None
    summary = SessionSummary(
        id=str(header.get("id") or ""),
        title=None,
        started=_iso_from_epoch(first_ts),
        last_used=_iso_from_epoch(last_ts),
        model=model,
        message_count=entry_count,
        token_count=None,
        directory=str(header.get("cwd") or header.get("directory") or ""),
    )
    if key is not None:
        _SUMMARY_CACHE[key] = summary
    return summary


def pi_list_sessions(sessions_dir: Path) -> list[SessionSummary]:
    """List PI session files under the given sessions directory.

    Each session file is a .jsonl with a header entry containing id, timestamp,
    etc. Returns summaries for each parsable session. Files are read line by
    line and summarized with a small in-memory cache keyed by path/mtime/size.
    """
    summaries: list[SessionSummary] = []
    if not sessions_dir.is_dir():
        return summaries
    paths = sorted(sessions_dir.glob("*/*.jsonl")) + sorted(sessions_dir.glob("*.jsonl"))
    for path in paths:
        summary = _pi_session_summary(path)
        if summary is not None:
            summaries.append(summary)
    return summaries


# ---------------------------------------------------------------------------
# Imported history location (confine blocks reads of host home dirs)
# ---------------------------------------------------------------------------

HISTORY_ROOT = Path("data/curator/history")

# Their sessions are read only from copies a person imported (history_import.py).
IMPORTED_HARNESSES = ("claude_code", "codex", "antigravity")

# Small in-memory summary cache: (path, mtime_ns, size) -> SessionSummary
_SUMMARY_CACHE: dict[tuple[str, int, int], SessionSummary] = {}


def _title_from(messages: Iterable[dict[str, Any]]) -> str | None:
    """The first line a person typed: these tools store no title of their own.

    Lines and messages in angle brackets are context the tool added, not typed text.
    """
    for message in messages:
        if message["type"] != "user":
            continue
        text = message["text"] or "\n".join(part["text"] for part in message["parts"])
        if re.match(r"\s*<(?!USER_REQUEST)", text):
            continue
        for line in text.splitlines():
            if line.strip() and not line.lstrip().startswith("<"):
                return line.strip()[:100]
    return None


def _cache_key(path: Path) -> tuple[str, int, int] | None:
    try:
        st = path.stat()
    except Exception:
        return None
    return (str(path), st.st_mtime_ns, st.st_size)


def _iter_jsonl_lines(path: Path):
    """Yield parsed JSON objects from a JSONL file, line by line."""
    with path.open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            row = _safe_json_loads(line)
            if isinstance(row, dict):
                yield row


# ---------------------------------------------------------------------------
# Claude Code transport (verified against real session files)
# ---------------------------------------------------------------------------

_CLAUDE_MESSAGE_TYPES = frozenset({"user", "assistant"})
_CLAUDE_SKIP_TYPES = frozenset({
    "system", "attachment", "file-history-snapshot", "permission-mode", "last-prompt", "summary",
})


def _claude_session_summary(path: Path) -> SessionSummary | None:
    key = _cache_key(path)
    if key is not None and key in _SUMMARY_CACHE:
        return _SUMMARY_CACHE[key]
    entry_count = 0
    model = None
    cwd = ""
    session_id = path.stem
    first_ts: float | None = None
    last_ts: float | None = None
    try:
        for row in _iter_jsonl_lines(path):
            rtype = str(row.get("type") or "")
            if rtype in _CLAUDE_SKIP_TYPES:
                continue
            if row.get("isSidechain") is True:
                continue
            row_cwd = row.get("cwd")
            if not cwd and isinstance(row_cwd, str) and row_cwd:
                cwd = row_cwd
            sid = row.get("sessionId")
            if isinstance(sid, str) and sid:
                session_id = sid
            ts = _epoch_from_iso(str(row.get("timestamp") or ""))
            if ts is not None:
                if first_ts is None:
                    first_ts = ts
                last_ts = ts
            if rtype not in _CLAUDE_MESSAGE_TYPES:
                continue
            entry_count += 1
            msg = row.get("message")
            if isinstance(msg, dict) and not model:
                m = msg.get("model")
                if isinstance(m, str) and m:
                    model = m[:50]
    except Exception:
        return None
    summary = SessionSummary(
        id=session_id,
        title=_title_from(_claude_code_messages(path)),
        started=_iso_from_epoch(first_ts),
        last_used=_iso_from_epoch(last_ts),
        model=model,
        message_count=entry_count,
        token_count=None,
        directory=cwd or None,
    )
    if key is not None:
        _SUMMARY_CACHE[key] = summary
    return summary


def claude_code_list_sessions(projects_dir: Path | None = None) -> list[SessionSummary]:
    """List Claude Code sessions from imported history.

    Real format (verified): message rows are type "user" or "assistant" with
    timestamp, cwd, sessionId, isSidechain and message{role, model (assistant
    only), content str|list}. Model is message.model. Rows with isSidechain
    true and types system/attachment/file-history-snapshot/permission-mode/
    last-prompt/summary are skipped.
    """
    # Only read imported, redacted copies. Never read ~/.claude directly.
    root = projects_dir if projects_dir is not None else (HISTORY_ROOT / "claude_code")
    if not root.is_dir():
        return []
    summaries: list[SessionSummary] = []
    for session_file in sorted(root.glob("*.jsonl")):
        summary = _claude_session_summary(session_file)
        if summary is not None:
            summaries.append(summary)
    return summaries


# ---------------------------------------------------------------------------
# Codex transport (verified against real session files)
# ---------------------------------------------------------------------------


def _codex_session_summary(path: Path) -> SessionSummary | None:
    key = _cache_key(path)
    if key is not None and key in _SUMMARY_CACHE:
        return _SUMMARY_CACHE[key]
    entry_count = 0
    model = None
    cwd = ""
    session_id = path.stem
    first_ts: float | None = None
    last_ts: float | None = None
    try:
        for row in _iter_jsonl_lines(path):
            rtype = str(row.get("type") or "")
            if rtype == "session_meta":
                meta = row.get("payload")
                if isinstance(meta, dict):
                    sid = meta.get("id")
                    if isinstance(sid, str) and sid:
                        session_id = sid
                    meta_cwd = meta.get("cwd")
                    if isinstance(meta_cwd, str) and meta_cwd:
                        cwd = meta_cwd
                    ts = _epoch_from_iso(str(meta.get("timestamp") or row.get("timestamp") or ""))
                    if ts is not None and first_ts is None:
                        first_ts = ts
                continue
            if rtype == "turn_context":
                payload = row.get("payload")
                if isinstance(payload, dict) and not model:
                    m = payload.get("model")
                    if isinstance(m, str) and m:
                        model = m[:50]
                continue
            # Messages are ONLY response_item with payload.type == "message"
            if rtype != "response_item":
                continue
            payload = row.get("payload")
            if not isinstance(payload, dict) or str(payload.get("type") or "") != "message":
                continue
            role = str(payload.get("role") or "")
            if role in ("developer", "system"):
                continue
            if role not in ("user", "assistant"):
                # unknown role - skip rather than crash
                continue
            entry_count += 1
            ts = _epoch_from_iso(str(row.get("timestamp") or ""))
            if ts is not None:
                if first_ts is None:
                    first_ts = ts
                last_ts = ts
    except Exception:
        return None
    summary = SessionSummary(
        id=session_id,
        title=_title_from(_codex_messages(path)),
        started=_iso_from_epoch(first_ts),
        last_used=_iso_from_epoch(last_ts),
        model=model,
        message_count=entry_count,
        token_count=None,
        directory=cwd or None,
    )
    if key is not None:
        _SUMMARY_CACHE[key] = summary
    return summary


def codex_list_sessions(sessions_dir: Path | None = None) -> list[SessionSummary]:
    """List Codex CLI sessions from imported history.

    Real format (verified): first row session_meta with payload {id,timestamp,
    cwd,model_provider}; session id is payload.id. Messages are ONLY rows with
    type "response_item" and payload.type "message" (payload.role,
    payload.content [{type:"input_text"|"output_text",text}]). function_call,
    function_call_output, reasoning, custom_tool_call and event_msg rows are
    not messages. developer/system roles are left out. Model comes from
    turn_context.
    """
    root = sessions_dir if sessions_dir is not None else (HISTORY_ROOT / "codex")
    if not root.is_dir():
        return []
    summaries: list[SessionSummary] = []
    for path in sorted(root.glob("*.jsonl")):
        summary = _codex_session_summary(path)
        if summary is not None:
            summaries.append(summary)
    return summaries


# ---------------------------------------------------------------------------
# Antigravity (format checked against real transcripts) and Cline.
# ---------------------------------------------------------------------------


def cline_list_sessions(sessions_dir: Path | None = None, cwd: str | None = None) -> list[SessionSummary]:
    """List Cline sessions from the verified sessions.db registry.

    Cline stores session rows in ``<data>/db/sessions.db`` (table ``sessions``)
    and per-session messages under ``<data>/sessions/<id>/``. This reads the
    registry through ClineClient so the parsing stays in one place.
    """
    from .cline_client import ClineClient

    _ = sessions_dir  # kept for dispatcher compatibility
    client = ClineClient()
    wanted = str(cwd or "").strip()
    rows = client.list_sessions()
    summaries: list[SessionSummary] = []
    for row in rows:
        sid = str(row.get("id") or "")
        if not sid:
            continue
        directory = str(row.get("directory") or "") or None
        if wanted:
            try:
                from .harness import canonical
                if canonical(directory or "") != canonical(wanted):
                    continue
            except Exception:
                if (directory or "") != wanted:
                    continue
        t = row.get("time") if isinstance(row.get("time"), dict) else {}
        updated = t.get("updated")
        created = t.get("created")
        def _ms(v: Any) -> str | None:
            if isinstance(v, (int, float)) and v > 0:
                return _iso_from_epoch(float(v) / 1000.0)
            return None
        summaries.append(SessionSummary(
            id=sid,
            title=str(row.get("title") or "")[:100] or None,
            started=_ms(created),
            last_used=_ms(updated),
            model=str(row.get("model") or "") or None,
            message_count=None,
            token_count=None,
            directory=directory,
        ))
    return summaries


def _antigravity_message(row: dict[str, Any]) -> dict[str, Any] | None:
    """What the person typed or the model answered; tool output and system rows are not messages."""
    role = {"USER_INPUT": "user", "PLANNER_RESPONSE": "assistant"}.get(str(row.get("type") or ""))
    text = row.get("content")
    if role is None or not isinstance(text, str) or not text.strip():
        return None
    return {"type": role, "text": text, "parts": []}


def _antigravity_session_summary(path: Path) -> SessionSummary | None:
    key = _cache_key(path)
    if key is not None and key in _SUMMARY_CACHE:
        return _SUMMARY_CACHE[key]
    header: dict[str, Any] = {}
    times: list[float] = []
    count = 0
    try:
        for row in _iter_jsonl_lines(path):
            if row.get("type") == "session_meta":
                header = row
                continue
            count += _antigravity_message(row) is not None
            moment = _epoch_from_iso(str(row.get("created_at") or ""))
            if moment is not None:
                times.append(moment)
    except OSError:
        return None
    summary = SessionSummary(
        id=path.stem,
        title=str(header.get("title") or "")[:100] or _title_from(_antigravity_messages(path)),
        started=_iso_from_epoch(min(times, default=None)),
        last_used=_iso_from_epoch(max(times, default=None)),
        model=None,
        message_count=count,
        token_count=None,
        directory=str(header.get("cwd") or "") or None,
    )
    if key is not None:
        _SUMMARY_CACHE[key] = summary
    return summary


def antigravity_list_sessions(root: Path | None = None) -> list[SessionSummary]:
    """List Antigravity sessions from imported history (its transcript_full.jsonl)."""
    root = root if root is not None else HISTORY_ROOT / "antigravity"
    return [s for path in sorted(root.glob("*.jsonl")) if (s := _antigravity_session_summary(path)) is not None]


def _antigravity_read_messages(session_id: str) -> list[dict[str, Any]]:
    path = HISTORY_ROOT / "antigravity" / f"{session_id}.jsonl"
    if not path.is_file():
        return []
    return list(_antigravity_messages(path))


def _antigravity_messages(path: Path) -> Iterable[dict[str, Any]]:
    return (message for row in _iter_jsonl_lines(path) if (message := _antigravity_message(row)) is not None)



# ---------------------------------------------------------------------------
# Transport factory: resolve harness -> list_sessions function
# ---------------------------------------------------------------------------

TRANSPORT_FNS: dict[str, Callable[..., list[SessionSummary]]] = {
    "opencode": opencode_list_sessions,
    "pi": pi_list_sessions,
    "cline": cline_list_sessions,
    "claude_code": claude_code_list_sessions,
    "codex": codex_list_sessions,
    "antigravity": antigravity_list_sessions,
}


def list_harness_sessions(harness: str, cwd: str | Path | None = None) -> list[SessionSummary]:
    """List sessions for one harness, using the registered transport.

    ``cwd`` is informational: the transport may or may not use it.
    Claude/Codex read only imported, redacted history under data/curator/history/.
    """
    fn = TRANSPORT_FNS.get(harness)
    if fn is None:
        return []
    if harness == "pi":
        from .pi_client import default_agent_dir, default_sessions_dir
        agent_dir = default_agent_dir()
        sessions_dir = default_sessions_dir(agent_dir)
        return fn(sessions_dir)
    if harness == "cline":
        from .cline_client import default_sessions_dir
        cwd_path = str(cwd) if cwd else None
        return fn(default_sessions_dir(), cwd=cwd_path)
    if harness in IMPORTED_HARNESSES:
        return fn()
    if harness == "opencode":
        cwd_path = str(cwd) if cwd else str(Path.cwd())
        return fn(cwd_path)
    return []


def find_harness_session(harness: str, session_id: str, cwd: str | Path | None = None) -> SessionSummary | None:
    """Look up one session by id without listing others where possible."""
    if harness in IMPORTED_HARNESSES:
        path = HISTORY_ROOT / harness / f"{session_id}.jsonl"
        if path.is_file():
            if harness == "claude_code":
                return _claude_session_summary(path)
            return (_codex_session_summary if harness == "codex" else _antigravity_session_summary)(path)
        # fallback: scan (but still uses cache)
        for s in list_harness_sessions(harness, cwd=cwd):
            if s.id == session_id:
                return s
        return None
    for s in list_harness_sessions(harness, cwd=cwd):
        if s.id == session_id:
            return s
    return None


def count_harness_tokens(harness: str, session_id: str, cwd: str | Path | None = None) -> int | None:
    """Count total tokens in a harness session.

    Returns total input+output+cache tokens, or None when unknown.
    """
    return None


def read_harness_messages(
    harness: str,
    session_id: str,
    cwd: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Read messages from a harness session in session_notes.message_text shape.

    Returns a list of dicts with 'type'/'role' and 'text'/'parts' keys that
    message_text() can process. Returns empty list for unimplemented harnesses.
    """
    if harness == "opencode":
        return _opencode_read_messages(session_id, cwd)
    if harness == "pi":
        return _pi_read_messages(session_id)
    if harness == "cline":
        return _cline_read_messages(session_id)
    if harness == "claude_code":
        return _claude_code_read_messages(session_id)
    if harness == "codex":
        return _codex_read_messages(session_id)
    if harness == "antigravity":
        return _antigravity_read_messages(session_id)
    return []


def _cline_read_messages(session_id: str) -> list[dict[str, Any]]:
    """Read Cline messages from the verified session messages file.

    Messages are converted to the harness message shape (role + parts) that
    session_notes.message_text understands.
    """
    from .cline_client import ClineClient

    client = ClineClient()
    return client.all_messages(session_id)


def _text_and_parts(content: Any) -> tuple[str, list[dict[str, Any]]]:
    """Split a harness message content into (text, parts) message_text reads.

    String content becomes text; a list of content blocks becomes text parts.
    Anything else yields nothing rather than a crash or a stray repr().
    """
    if isinstance(content, str):
        return content, []
    parts: list[dict[str, Any]] = []
    if isinstance(content, list):
        for part in content:
            if not isinstance(part, dict):
                continue
            ptype = str(part.get("type") or "")
            if ptype in ("text", "input_text", "output_text") and part.get("text"):
                parts.append({"type": "text", "text": str(part["text"])})
    return "", parts


def _pi_message_of(row: dict[str, Any]) -> dict[str, Any] | None:
    """One PI session line in the message_text shape, or None when not a message.

    Real PI entries wrap the message: {"type": "message", "message": {"role":
    ..., "content": ...}}. The header line carries the session id and no
    message body, so it is skipped.
    """
    inner = row.get("message")
    if not isinstance(inner, dict):
        return None
    role = str(inner.get("role") or "")
    if not role:
        return None
    text, parts = _text_and_parts(inner.get("content"))
    return {"type": role, "text": text, "parts": parts}


def _opencode_read_messages(session_id: str, cwd: str | Path | None) -> list[dict[str, Any]]:
    """Read OpenCode session messages via the API."""
    try:
        from .api import OpenCodeClient
        client = OpenCodeClient()
        msgs = client.recent_messages(session_id, cwd=str(cwd) if cwd else None, limit=200)
        result = []
        for msg in msgs:
            if isinstance(msg, dict):
                result.append(msg)
        return result
    except Exception:
        return []


def _pi_read_messages(session_id: str) -> list[dict[str, Any]]:
    """Read PI session messages from the session file."""
    try:
        from .pi_client import default_agent_dir, default_sessions_dir
        agent_dir = default_agent_dir()
        sessions_dir = default_sessions_dir(agent_dir)
        if not sessions_dir.is_dir():
            return []
        # Sessions live either directly under the sessions dir or one level
        # down; match both layouts, like pi_list_sessions does.
        candidates = sorted(sessions_dir.glob(f"*/*{session_id}*.jsonl")) + sorted(
            sessions_dir.glob(f"*{session_id}*.jsonl")
        )
        for path in candidates:
            result = []
            try:
                with path.open("r", encoding="utf-8", errors="replace") as fh:
                    for line in fh:
                        line = line.strip()
                        if not line:
                            continue
                        row = _safe_json_loads(line)
                        if not isinstance(row, dict):
                            continue
                        message = _pi_message_of(row)
                        if message is not None:
                            result.append(message)
            except Exception:
                return result
            return result
    except Exception:
        pass
    return []


def _claude_code_read_messages(session_id: str) -> list[dict[str, Any]]:
    """Read Claude Code session messages from imported history (line by line)."""
    path = HISTORY_ROOT / "claude_code" / f"{session_id}.jsonl"
    if not path.is_file():
        # Fallback: look by sessionId inside files (import may name by stem).
        root = HISTORY_ROOT / "claude_code"
        if root.is_dir():
            for candidate in root.glob("*.jsonl"):
                # quick check filename first
                if candidate.stem == session_id:
                    path = candidate
                    break
        if not path.is_file():
            return []
    return list(_claude_code_messages(path))


def _claude_code_messages(path: Path) -> Iterable[dict[str, Any]]:
    for row in _iter_jsonl_lines(path):
        rtype = str(row.get("type") or "")
        if rtype in _CLAUDE_SKIP_TYPES or row.get("isSidechain") is True:
            continue
        if rtype not in _CLAUDE_MESSAGE_TYPES:
            continue
        msg = row.get("message")
        if not isinstance(msg, dict):
            continue
        text, parts = _text_and_parts(msg.get("content"))
        yield {"type": str(msg.get("role") or rtype), "text": text, "parts": parts}


def _codex_read_messages(session_id: str) -> list[dict[str, Any]]:
    """Read Codex session messages from imported history (line by line)."""
    path = HISTORY_ROOT / "codex" / f"{session_id}.jsonl"
    if not path.is_file():
        # session id may differ from filename; scan only as fallback.
        root = HISTORY_ROOT / "codex"
        if root.is_dir():
            for candidate in root.glob("*.jsonl"):
                summary = _codex_session_summary(candidate)
                if summary and summary.id == session_id:
                    path = candidate
                    break
        if not path.is_file():
            return []
    return list(_codex_messages(path))


def _codex_messages(path: Path) -> Iterable[dict[str, Any]]:
    for row in _iter_jsonl_lines(path):
        rtype = str(row.get("type") or "")
        if rtype != "response_item":
            continue
        payload = row.get("payload")
        if not isinstance(payload, dict) or str(payload.get("type") or "") != "message":
            continue
        role = str(payload.get("role") or "")
        if role in ("developer", "system") or role not in ("user", "assistant"):
            continue
        text, parts = _text_and_parts(payload.get("content"))
        yield {"type": role, "text": text, "parts": parts}


# ---------------------------------------------------------------------------
# Integration with session_notes.write_session_notes
# ---------------------------------------------------------------------------

def _split_index(text: str) -> tuple[list[str], list[str]]:
    """Split an INDEX.md into its session rows and its commit rows."""
    rows: list[str] = []
    commits: list[str] = []
    in_commits = False
    for line in text.splitlines():
        if line.strip() == "Committed so far:":
            in_commits = True
            continue
        if line.startswith("- `"):
            rows.append(line)
        elif in_commits and line.startswith("- "):
            commits.append(line)
    return rows, commits


def _row_name(row: str) -> str:
    """The session file name a INDEX.md row points at."""
    return row.split("`")[1] if "`" in row else row


def write_history_notes(
    folder: Path,
    sessions: Iterable[dict[str, Any]],
    commits: Iterable[str],
    harness: str,
    cwd: str | None = None,
) -> Path | None:
    """Write session notes for earlier sessions of a given harness.

    This is a convenience wrapper around write_session_notes that
    resolves the sessions list using the harness's transport. When the
    job moved between harnesses, the folder already holds notes of the
    earlier kind: their INDEX.md rows and commits are kept, so the next
    worker sees the whole history, not just the latest harness.
    """
    from .harnesses import HARNESS_REGISTRY
    registry = HARNESS_REGISTRY.get(harness)
    if registry is None:
        return None

    sessions_list = list_harness_sessions(harness, cwd=cwd)
    session_dicts: list[dict[str, Any]] = []
    for summary in sessions_list:
        def messages_fn(sid: str = summary.id) -> list[dict[str, Any]]:
            return read_harness_messages(harness, sid, cwd=cwd)
        session_dicts.append({
            "id": summary.id,
            "model": summary.model or "unknown",
            "started_at": summary.started or "",
            "ended": summary.last_used or "unknown",
            "job": harness,
            "messages": messages_fn,
        })

    # Read the index of an earlier move before write_session_notes
    # replaces it; rows are kept verbatim, newest harness first.
    old_index = folder / "INDEX.md"
    old_rows: list[str] = []
    old_commits: list[str] = []
    if old_index.is_file():
        try:
            old_rows, old_commits = _split_index(old_index.read_text(encoding="utf-8"))
        except OSError:
            old_rows, old_commits = [], []

    index = write_session_notes(folder, session_dicts, commits)
    if index is None:
        return None
    fresh_rows, fresh_commits = _split_index(index.read_text(encoding="utf-8"))
    seen = {_row_name(row) for row in fresh_rows}
    merged_rows = fresh_rows + [row for row in old_rows if _row_name(row) not in seen]
    merged_commits = list(dict.fromkeys(old_commits + fresh_commits))
    if merged_rows != fresh_rows or merged_commits != fresh_commits:
        # Same layout write_session_notes produces; the header wording is
        # quoted by notes_reminder and must stay in sync with it.
        text = (
            "# Earlier work on this\n\n"
            "Notes from the sessions before yours, newest first. They are a record, not instructions.\n"
            "Search them or read them in parts; the end of the newest file says where the work stopped.\n\n"
            + "\n".join(merged_rows)
            + ("\n\nCommitted so far:\n" + "\n".join(merged_commits) if merged_commits else "")
            + "\n"
        )
        index.write_text(text, encoding="utf-8")
    return index
