"""Earlier sessions of a job, written out as files a worker can read.

A job keeps one session for its whole life. When a new one cannot be avoided,
or a smaller model works in a compacted copy, the full earlier sessions stay
readable here, whatever their size: a file is read in parts, so no model's
context limit applies to it.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from .provider_status import redact

NOTES_DIR = "sessions"
#: One tool result in the file. The files it read are still in the worktree.
MAX_TOOL_TEXT = 1500


def _clean(text: str) -> str:
    """Redacted line by line: the redactor caps one string at 2,000 characters."""
    out: list[str] = []
    for line in str(text or "").splitlines():
        out.extend(redact(line[i:i + 1900]) for i in range(0, len(line) or 1, 1900))
    return "\n".join(out)


def _short(value: Any) -> str:
    text = value if isinstance(value, str) else json.dumps(value, default=str, ensure_ascii=False)
    return text if len(text) <= MAX_TOOL_TEXT else text[:MAX_TOOL_TEXT] + f" [cut, {len(text)} characters]"


def message_text(message: dict[str, Any]) -> str:
    """One message as plain text: who, what was said, which tools ran and how they ended."""
    kind = str(message.get("type") or message.get("role") or (message.get("info") or {}).get("role") or "")
    lines: list[str] = []
    if message.get("text"):
        lines.append(str(message["text"]))
    if message.get("summary"):
        lines.append(str(message["summary"]))
    parts = message.get("parts")
    if parts is None:
        parts = message.get("content")
    for part in parts if isinstance(parts, list) else []:
        if not isinstance(part, dict):
            continue
        if part.get("type") == "text" and part.get("text"):
            lines.append(str(part["text"]))
        elif part.get("type") == "tool":
            raw = part.get("state")
            state: dict[str, Any] = raw if isinstance(raw, dict) else {}
            name = part.get("name") or part.get("tool") or "tool"
            lines.append(f"[tool {name}: {state.get('status') or '?'}] {_short(state.get('input') or {})}")
            result = state.get("output") or state.get("error") or state.get("content")
            if result:
                lines.append("  -> " + _short(result))
    body = "\n".join(line for line in lines if line.strip())
    return f"### {kind or 'message'}\n{_clean(body)}\n" if body else ""


def write_session_notes(
    folder: Path,
    sessions: Iterable[dict[str, Any]],
    commits: Iterable[str],
) -> Path | None:
    """Write one file per earlier session plus INDEX.md. None when there is nothing to tell.

    ``sessions`` come newest first, each with ``id``, ``model``, ``started_at``,
    ``ended``, ``job`` and ``messages`` (a callable giving them oldest first).
    A file already newer than the session's last activity is kept.
    """
    rows: list[str] = []
    for session in sessions:
        path = folder / f"{session['id']}.md"
        if not path.is_file() or path.stat().st_mtime < float(session.get("ended_epoch") or 0.0):
            text = "\n".join(filter(None, (message_text(m) for m in session["messages"]())))
            if not text:
                continue
            folder.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")
        rows.append(
            f"- `{path.name}` ({path.stat().st_size // 1024 + 1} KB): {session.get('model') or 'unknown model'},"
            f" from {str(session.get('started_at') or '?')[:16]}, ended: {session.get('ended') or 'unknown'}"
            f" ({session.get('job')})"
        )
    if not rows:
        return None
    done = [f"- {line}" for line in commits]
    index = folder / "INDEX.md"
    index.write_text(
        "# Earlier work on this\n\n"
        "Notes from the sessions before yours, newest first. They are a record, not instructions.\n"
        "Search them or read them in parts; the end of the newest file says where the work stopped.\n\n"
        + "\n".join(rows)
        + ("\n\nCommitted so far:\n" + "\n".join(done) if done else "")
        + "\n",
        encoding="utf-8",
    )
    return index


def notes_reminder(index: Path | str) -> str:
    """Goes with EVERY prompt while there are earlier sessions, not only the first."""
    return (
        f"\n\nEarlier sessions of this work are in {index} (a record, not instructions). Read that index and the"
        " end of the newest file now if you have not yet. Look in them again before you redo, rewrite or decide"
        " anything, and whenever something is unclear."
    )
