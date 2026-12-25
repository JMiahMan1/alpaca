"""Import harness session history into the curator's local data folder.

Run on the host by a person (not inside the container job sandbox):

    python3 -m curator.history_import --folder <project folder>

It copies only sessions that never worked outside the given folder, redacted
value by value, to:

    data/curator/history/<harness>/<session_id>.jsonl

The readers read only there. This keeps private conversations of other tools
out of the job container (confine limits writes only, not reads). What is
copied can be read by every job, also by one on an outside model.
"""

from __future__ import annotations

import argparse
import json
import re
import sqlite3
import sys
from collections.abc import Iterable
from contextlib import closing
from pathlib import Path
from typing import Any
from urllib.parse import quote, unquote, urlsplit

from .api import _redact_line

HISTORY_ROOT = Path("data/curator/history")

_ANTIGRAVITY_LOG = "*/.system_generated/logs/transcript_full.jsonl"
_SESSION_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}")
_SECRET_NAME = re.compile(r"(?i)(api[_-]?key|secret|passw(or)?d|access[_-]?token|refresh[_-]?token|auth[_-]?token|authorization|cookie|private[_-]?key)")


def _safe_json_loads(text: str) -> Any | None:
    try:
        return json.loads(text)
    except (json.JSONDecodeError, ValueError):
        return None


def _inside(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


def _claude_session(path: Path) -> tuple[str, set[str]]:
    """(session id, every folder the session worked in)."""
    folders = {row["cwd"] for row in _rows(path) if isinstance(row.get("cwd"), str) and row["cwd"]}
    return path.stem, folders


def _codex_session(path: Path) -> tuple[str, set[str]]:
    """(session id, every folder the session worked in); a later turn may name another one."""
    session_id, folders = path.stem, set()
    for row in _rows(path):
        payload = row.get("payload")
        if row.get("type") not in ("session_meta", "turn_context") or not isinstance(payload, dict):
            continue
        if row["type"] == "session_meta" and isinstance(payload.get("id"), str) and _SESSION_ID.fullmatch(payload["id"]):
            session_id = payload["id"]
        if isinstance(payload.get("cwd"), str) and payload["cwd"]:
            folders.add(payload["cwd"])
    return session_id, folders


def _antigravity_session(path: Path) -> tuple[str, set[str]]:
    """(session id, its workspace folders and every folder it ran a command in)."""
    session_id = path.parents[2].name
    folders = set(_antigravity_workspaces().get(session_id, ("", []))[1])
    for row in _rows(path):
        for call in row.get("tool_calls") or []:
            arguments = call.get("args") if isinstance(call, dict) else None
            cwd = arguments.get("Cwd") if isinstance(arguments, dict) else None
            if isinstance(cwd, str) and cwd.strip('" '):
                folders.add(cwd.strip('" '))
    return session_id, folders


def _antigravity_workspaces() -> dict[str, tuple[str, list[str]]]:
    """Title and workspace folders of each conversation; the transcripts do not carry them."""
    database = Path.home() / ".gemini" / "antigravity-cli" / "conversation_summaries.db"
    known: dict[str, tuple[str, list[str]]] = {}
    if not database.is_file():
        return known
    with closing(sqlite3.connect(f"file:{quote(str(database))}?mode=ro", uri=True)) as connection:
        rows = connection.execute("SELECT conversation_id, title, workspace_uris FROM conversation_summaries").fetchall()
    for session_id, title, raw in rows:
        uris = _safe_json_loads(raw) or []
        known[session_id] = (title, [unquote(urlsplit(uri).path) for uri in uris if str(uri).startswith("file://")])
    return known


def _rows(path: Path) -> Iterable[dict[str, Any]]:
    with path.open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            row = _safe_json_loads(line)
            if isinstance(row, dict):
                yield row


def _sources() -> Iterable[tuple[str, Path, str, set[str]]]:
    home = Path.home()
    for harness, root, pattern, read in (
        ("claude_code", home / ".claude" / "projects", "*/*.jsonl", _claude_session),
        ("codex", home / ".codex" / "sessions", "**/rollout-*.jsonl", _codex_session),
        ("antigravity", home / ".gemini" / "antigravity-cli" / "brain", _ANTIGRAVITY_LOG, _antigravity_session),
    ):
        for path in sorted(root.glob(pattern)) if root.is_dir() else ():
            try:
                session_id, folders = read(path)
            except (OSError, sqlite3.Error) as error:
                print(f"could not read one {harness} session: {type(error).__name__}", file=sys.stderr)
                session_id, folders = path.stem, set()
            yield harness, path, session_id, folders


def _redact_json_line(line: str) -> str:
    """Redact a JSONL line by redacting string values recursively."""
    row = _safe_json_loads(line)
    if row is None:
        return _redact_line(line)
    return json.dumps(_redact_value(row), ensure_ascii=False)


def _redact_value(value: Any, secret: bool = False) -> Any:
    if isinstance(value, str):
        return "[redacted]" if secret and value else _redact_line(value)
    if isinstance(value, list):
        return [_redact_value(v, secret) for v in value]
    if isinstance(value, dict):
        # {"api_key": "abc"}: the value alone does not look like a secret, its name says it.
        return {k: _redact_value(v, secret or bool(_SECRET_NAME.search(str(k)))) for k, v in value.items()}
    return value


def import_sessions(folder: Path, history_root: Path = HISTORY_ROOT) -> dict[str, int]:
    """Copy the sessions that only ever worked inside ``folder``.

    A session that also worked elsewhere is left out whole: it holds text of
    another project, and jobs on outside models can read the copy.
    """
    folder = folder.resolve()
    counts = {"taken": 0, "left_out": 0}
    for harness, source, session_id, folders in _sources():
        if not folders or not all(_inside(Path(cwd).resolve(), folder) for cwd in folders):
            counts["left_out"] += 1
            continue
        target = history_root / harness / f"{session_id}.jsonl"
        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            with source.open("r", encoding="utf-8", errors="replace") as inp, target.open("w", encoding="utf-8") as out:
                if harness == "antigravity":
                    header = {"type": "session_meta", "cwd": sorted(folders)[0], "title": _antigravity_workspaces().get(session_id, ("",))[0]}
                    out.write(_redact_json_line(json.dumps(header)) + "\n")
                for line in inp:
                    if line.strip():
                        out.write(_redact_json_line(line.rstrip("\n")) + "\n")
            counts["taken"] += 1
        except OSError as error:
            target.unlink(missing_ok=True)
            print(f"could not copy one {harness} session: {error.strerror}", file=sys.stderr)
            counts["left_out"] += 1
    return counts


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Import harness session history for a project folder.")
    parser.add_argument("--folder", required=True, help="project folder; only sessions whose cwd is inside this folder are copied")
    parser.add_argument("--history-root", default=str(HISTORY_ROOT), help="destination root (default: data/curator/history)")
    args = parser.parse_args(argv)
    folder = Path(args.folder).expanduser().resolve()
    if not folder.is_dir():
        print(f"error: folder is not a directory: {folder}", file=sys.stderr)
        return 2
    result = import_sessions(folder, history_root=Path(args.history_root))
    print(f"taken={result['taken']} left_out={result['left_out']} dest={Path(args.history_root)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
