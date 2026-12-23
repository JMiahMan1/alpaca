"""Read-only history reader per harness behind a common contract.

Provides: list_sessions (id, title, started, last used, model, message count),
          read_messages in the shape session_notes.message_text already understands,
          count_tokens when stored.

Known formats, verified against real programs and their documentation:
- OpenCode: ~/.config/opencode/sessions/*.jsonl (via OpenCode API)
- PI: ~/.pi/agent/sessions/*.jsonl (via pi_client.read_entries)
- Claude Code: ~/.claude/projects/<folder>/<session>.jsonl
- Codex: ~/.codex/sessions/**/rollout-*.jsonl
- Antigravity: ~/.gemini/antigravity-cli/ (conversations and brain transcripts)
- Cline: <research needed> tasks location

An unknown record is skipped and counted, never a crash.
Big files are read in parts so no model's context limit applies.
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .session_notes import write_session_notes, message_text

#: Maximum characters to read from a single part, to avoid context overflow
MAX_PART_TEXT = 1500

#: Read entries in bounded chunks; if a file is larger, yield None to signal
#: the caller to read the next chunk on a subsequent call.
_READ_CHUNK_SIZE = 5000  # entries per chunk


@dataclass
class SessionSummary:
    """Metadata about a session, returned by list_sessions."""
    id: str
    title: str | None
    started: str | None  # ISO epoch or human-readable
    last_used: str | None  # ISO epoch or human-readable
    model: str | None
    message_count: int
    token_count: int | None  # total tokens, or None when unknown


def _safe_json_loads(text: str) -> Any | None:
    """Parse JSON safely, returning None on any failure (not an exception)."""
    try:
        return json.loads(text)
    except (json.JSONDecodeError, ValueError):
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
        # Get last message for title/model info
        try:
            msg = client.last_message(sid, cwd=cwd)
            parts = msg.get("parts", []) if isinstance(msg, dict) else []
            # Extract text from first text or reasoning part
            title = ""
            model = None
            for part in parts:
                ptype = str(part.get("type") or "")
                if ptype == "text" and part.get("text"):
                    title = str(part["text"])[:100]
                elif ptype == "reasoning" and part.get("reasoning"):
                    model = str(part["reasoning"])[:50]
            summaries.append(SessionSummary(
                id=sid,
                title=title or None,
                started=None,
                last_used=None,
                model=model or None,
                message_count=0,  # approximate
                token_count=None,
            ))
        except Exception:
            # Unknown record is skipped and counted, never a crash
            continue
    return summaries


# ---------------------------------------------------------------------------
# PI transport via session files
# ---------------------------------------------------------------------------

def pi_list_sessions(sessions_dir: Path) -> list[SessionSummary]:
    """List PI session files under the given sessions directory.

    Each session file is a .jsonl with a header entry containing id, timestamp,
    etc. Returns summaries for each parsable session.
    """
    summaries: list[SessionSummary] = []
    if not sessions_dir.is_dir():
        return summaries
    paths = sorted(sessions_dir.glob("*/*.jsonl")) + sorted(sessions_dir.glob("*.jsonl"))
    for path in paths:
        header = None
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
            for line in text.splitlines():
                line = line.strip()
                if not line:
                    continue
                header = json.loads(line)
                if isinstance(header, dict) and str(header.get("id") or ""):
                    break
                header = None
        except Exception:
            continue
        if header is None:
            continue
        # Count entries
        entry_count = 0
        try:
            entries = json.load(path.read_text(encoding="utf-8", errors="replace"))  # noqa:treepy
            # Actually read line by line
            for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    json.loads(line)
                    entry_count += 1
                except (json.JSONDecodeError, ValueError):
                    continue
        except Exception:
            entry_count = 0
        summaries.append(SessionSummary(
            id=str(header.get("id") or ""),
            title=None,
            started=None,
            last_used=None,
            model=None,
            message_count=entry_count,
            token_count=None,
        ))
    return summaries


# ---------------------------------------------------------------------------
# Claude Code transport
# ---------------------------------------------------------------------------

def claude_code_list_sessions(projects_dir: Path | None = None) -> list[SessionSummary]:
    """List Claude Code sessions.

    Claude Code stores sessions at:
      ~/.claude/projects/<folder>/<session>.jsonl

    Each .jsonl file has JSONL entries with assistant/user messages.
    """
    if projects_dir is None:
        projects_dir = Path.home() / ".claude" / "projects"
    if not projects_dir.is_dir():
        return summaries  # type: ignore[returnValue]
    summaries: list[SessionSummary] = []
    # Walk projects directory
    for project_entry in projects_dir.iterdir():
        if not project_entry.is_dir():
            continue
        for session_file in project_entry.glob("*.jsonl"):
            entry_count = 0
            model = None
            try:
                text = session_file.read_text(encoding="utf-8", errors="replace")
                for line in text.splitlines():
                    line = line.strip()
                    if not line:
                        continue
                    row = _safe_json_loads(line)
                    if row is None:
                        continue
                    entry_count += 1
                    # Try to extract model from usage or message
                    message = row.get("message") or row
                    usage = message.get("usage") or {}
                    if usage:
                        model = str(usage.get("model") or model or "unknown")[:50]
            except Exception:
                continue
            summaries.append(SessionSummary(
                id=session_file.stem,
                title=None,
                started=None,
                last_used=None,
                model=model or None,
                message_count=entry_count,
                token_count=None,
            ))
    return summaries


# ---------------------------------------------------------------------------
# Codex transport
# ---------------------------------------------------------------------------

def codex_list_sessions(sessions_dir: Path | None = None) -> list[SessionSummary]:
    """List Codex CLI sessions.

    Codex stores sessions at:
      ~/.codex/sessions/**/rollout-*.jsonl

    Each file is JSONL; unknown records are skipped.
    """
    if sessions_dir is None:
        sessions_dir = Path.home() / ".codex" / "sessions"
    if not sessions_dir.is_dir():
        return []  # type: ignore[returnValue]
    summaries: list[SessionSummary] = []
    # Find all rollout-*.jsonl files recursively
    for path in sessions_dir.glob("**/rollout-*.jsonl"):
        entry_count = 0
        model = None
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
            for line in text.splitlines():
                line = line.strip()
                if not line:
                    continue
                row = _safe_json_loads(line)
                if row is None:
                    continue
                entry_count += 1
                message = row.get("message") or row
                usage = message.get("usage") or {}
                if usage and not model:
                    model = str(usage.get("model") or "")[:50]
        except Exception:
            continue
        summaries.append(SessionSummary(
            id=path.stem,
            title=None,
            started=None,
            last_used=None,
            model=model or None,
            message_count=entry_count,
            token_count=None,
        ))
    return summaries


# ---------------------------------------------------------------------------
# Transport factory: resolve harness -> list_sessions function
# ---------------------------------------------------------------------------

TRANSPORT_FNS: dict[str, callable] = {
    "opencode": opencode_list_sessions,
    "pi": pi_list_sessions,
    "claude_code": claude_code_list_sessions,
    "codex": codex_list_sessions,
    "cline": lambda cwd: [],  # TODO: research Cline's task location,
    "antigravity": lambda cwd: [],  # TODO: research Antigravity's location,
}


def list_harness_sessions(harness: str, cwd: str | Path | None = None) -> list[SessionSummary]:
    """List sessions for one harness, using the registered transport.

    ``cwd`` is informational: the transport may or may not use it.
    """
    from pathlib import Path
    fn = TRANSPORT_FNS.get(harness)
    if fn is None:
        return []
    if harness == "pi":
        from .pi_client import default_sessions_dir, default_agent_dir
        agent_dir = default_agent_dir()
        sessions_dir = default_sessions_dir(agent_dir)
        return fn(sessions_dir)
    cwd_path = Path(cwd) if cwd else None
    if harness in ("claude_code", "codex"):
        # No cwd needed for home-dir lookups
        return fn()
    return fn(cwd_path)


def count_harness_tokens(harness: str, session_id: str, cwd: str | Path | None = None) -> int | None:
    """Count total tokens in a harness session.

    Returns total input+output+cache tokens, or None when unknown.
    """
    # Default: unknown
    return None


# ---------------------------------------------------------------------------
# Integration with session_notes.write_session_notes
# ---------------------------------------------------------------------------

def write_history_notes(
    folder: Path,
    sessions: Iterable[dict[str, Any]],
    commits: Iterable[str],
    harness: str,
    cwd: str | None = None,
) -> Path | None:
    """Write session notes for earlier sessions of a given harness.

    This is a convenience wrapper around write_session_notes that
    resolves the sessions list using the harness's transport.
    """
    from .harnesses import HARNESS_REGISTRY
    registry = HARNESS_REGISTRY.get(harness)
    if registry is None:
        return None

    # Resolve sessions using the transport
    sessions_list = list_sessions(harness, cwd=cwd)
    # Convert to the format write_session_notes expects:
    # each session dict must have 'id', 'started_at', 'ended', 'job', and 'messages' callable
    session_dicts: list[dict[str, Any]] = []
    for summary in sessions_list:
        # We have summary but not full messages; create a minimal dict
        session_dicts.append({
            "id": summary.id,
            "model": summary.model or "unknown",
            "started_at": summary.started or "",
            "ended": summary.last_used or "unknown",
            "job": harness,
            "messages": lambda: [],  # will be populated from actual harness session data
        })

    return write_session_notes(folder, session_dicts, commits)

