"""Real Cline harness client.

This drives the local ``cline`` CLI (3.x) in headless JSON mode. It does not
reuse PI's RPC transport. Verified against cline@3.0.77:

- Headless run: ``cline --json [--provider P] [--model M] [-c CWD] [-t SEC] "prompt"``
  (or the prompt on stdin). ``--json`` streams NDJSON events to stdout.
- Resume the same session: add ``--id <session-id>``.
- Session registry: ``<data>/db/sessions.db`` table ``sessions``.
- Session messages: ``<data>/sessions/<session_id>/<session_id>.messages.json``

Keys come from Cline's own environment or config (for example
``OPENROUTER_API_KEY``, ``ANTHROPIC_API_KEY``, ``CLINE_API_KEY``, or
``cline auth ...`` stored config). Curator never passes a key on the command
line and never logs one.
"""

from __future__ import annotations

import contextlib
import json
import os
import signal
import sqlite3
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Any

from .harness import CommandResult, RunHandle, subprocess_runner


def cline_command(
    *,
    model: str = "",
    session_id: str = "",
    cwd: str = "",
    timeout_s: int | None = None,
    json_output: bool = True,
) -> list[str]:
    argv = [_cline_bin()]
    if json_output:
        argv.append("--json")
    if session_id:
        argv.extend(["--id", session_id])
    if cwd:
        argv.extend(["-c", cwd])
    if timeout_s is not None and timeout_s > 0:
        argv.extend(["-t", str(int(timeout_s))])
    provider, model_id = _split_model(model)
    if provider:
        argv.extend(["-P", provider])
    if model_id:
        argv.extend(["-m", model_id])
    return argv





def _data_dir() -> Path:
    raw = (os.environ.get("CLINE_DATA_DIR") or "").strip()
    if raw:
        return Path(raw).expanduser()
    return Path.home() / ".cline" / "data"


def default_data_dir() -> Path:
    """Default Cline data dir (``CLINE_DATA_DIR`` or ``~/.cline/data``)."""
    return _data_dir()


def default_sessions_dir(data_dir: Path | None = None) -> Path:
    """Directory containing per-session folders."""
    base = data_dir or _data_dir()
    return base / "sessions"


def _sessions_db() -> Path:
    return _data_dir() / "db" / "sessions.db"


def _split_model(model: str) -> tuple[str, str]:
    raw = (model or "").strip()
    if "/" in raw:
        provider, model_id = raw.split("/", 1)
        return provider.strip(), model_id.strip()
    return "", raw


def _cline_env() -> dict[str, str]:
    env = dict(os.environ)
    env.setdefault("CLINE_TRUST_WORKSPACE", "1")
    env.setdefault("CLINE_LOG_ENABLED", "0")
    return env


def _cline_bin() -> str:
    """Cline binary, read at call time so tests and deployments can override."""
    raw = (os.environ.get("CLINE_BIN") or "").strip()
    return raw or "cline"


def _table_columns(con: sqlite3.Connection, table: str) -> set[str]:
    try:
        rows = con.execute(f"PRAGMA table_info({table})").fetchall()
    except sqlite3.Error:
        return set()
    return {str(row[1]) for row in rows if row[1] is not None}


def _row_dict(row: sqlite3.Row, columns: set[str]) -> dict[str, Any]:
    return {name: row[name] for name in columns if name in row}


def _connect(db_path: Path) -> sqlite3.Connection | None:
    if not db_path.exists():
        return None
    try:
        con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=1.0)
    except (sqlite3.Error, OSError):
        return None
    con.row_factory = sqlite3.Row
    return con


def _load_session_row(session_id: str, *, db_path: Path | None = None) -> dict[str, Any] | None:
    path = db_path or _sessions_db()
    con = _connect(path)
    if con is None:
        return None
    try:
        columns = _table_columns(con, "sessions")
        if not columns or "session_id" not in columns:
            return None
        row = con.execute(
            "SELECT * FROM sessions WHERE session_id = ? LIMIT 1",
            (session_id,),
        ).fetchone()
        if row is None:
            return None
        return _row_dict(row, columns)
    except sqlite3.Error:
        return None
    finally:
        con.close()


def _session_json_path(session_id: str, *, db_path: Path | None = None) -> Path | None:
    candidate = default_data_dir() / "sessions" / session_id / f"{session_id}.json"
    if candidate.exists():
        return candidate
    return None


def _messages_path(session_id: str, *, db_path: Path | None = None) -> Path | None:
    row = _load_session_row(session_id, db_path=db_path)
    if row:
        raw = row.get("messages_path")
        if isinstance(raw, str) and raw.strip():
            p = Path(raw)
            if p.exists():
                return p
    sj = _session_json_path(session_id, db_path=db_path)
    if sj and sj.exists():
        try:
            data = json.loads(sj.read_text(encoding="utf-8", errors="replace"))
        except (OSError, json.JSONDecodeError):
            data = None
        if isinstance(data, dict):
            raw = data.get("messages_path")
            if isinstance(raw, str) and raw.strip():
                p = Path(raw)
                if p.exists():
                    return p
    candidate = default_data_dir() / "sessions" / session_id / f"{session_id}.messages.json"
    if candidate.exists():
        return candidate
    return None


def _read_messages_file(session_id: str, *, db_path: Path | None = None) -> list[dict[str, Any]]:
    path = _messages_path(session_id, db_path=db_path)
    if path is None:
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8", errors="replace"))
    except (OSError, json.JSONDecodeError):
        return []
    if isinstance(data, list):
        items = data
    elif isinstance(data, dict):
        raw = data.get("messages")
        items = raw if isinstance(raw, list) else []
    else:
        items = []
    return [m for m in items if isinstance(m, dict)]


def _text_from_content(content: Any) -> str:
    if isinstance(content, str):
        return content.strip()
    if not isinstance(content, list):
        return ""
    parts: list[str] = []
    for item in content:
        if not isinstance(item, dict):
            continue
        kind = item.get("type")
        if kind == "text":
            text = item.get("text")
            if isinstance(text, str) and text.strip():
                parts.append(text.strip())
        elif kind == "thinking":
            text = item.get("thinking")
            if isinstance(text, str) and text.strip():
                parts.append(text.strip())
        elif kind == "tool_result":
            text = item.get("content")
            if isinstance(text, str) and text.strip():
                parts.append(text.strip())
    return "\n".join(parts).strip()


def _tool_part(tool_use: dict[str, Any], tool_result: dict[str, Any] | None) -> dict[str, Any]:
    name = tool_use.get("name")
    state: dict[str, Any] = {
        "status": "completed",
        "input": tool_use.get("input") if isinstance(tool_use.get("input"), dict) else {},
    }
    if tool_result is not None:
        output = tool_result.get("content")
        if isinstance(output, (str, int, float, bool)):
            state["output"] = output
        elif output is not None:
            try:
                state["output"] = json.dumps(output, ensure_ascii=False)
            except (TypeError, ValueError):
                state["output"] = str(output)
        if tool_result.get("is_error") is True:
            state["status"] = "error"
            state["error"] = state.get("output")
    part: dict[str, Any] = {"type": "tool", "state": state}
    if isinstance(name, str) and name:
        part["tool"] = name
    return part


def _convert_message(raw: dict[str, Any]) -> dict[str, Any]:
    role = raw.get("role") if isinstance(raw.get("role"), str) else "assistant"
    parts: list[dict[str, Any]] = []
    content = raw.get("content")
    results: dict[str, dict[str, Any]] = {}
    if isinstance(content, list):
        for item in content:
            if isinstance(item, dict) and item.get("type") == "tool_result":
                tid = item.get("tool_use_id")
                if isinstance(tid, str) and tid:
                    results[tid] = item
    if isinstance(content, str):
        if content.strip():
            parts.append({"type": "text", "text": content})
    elif isinstance(content, list):
        for item in content:
            if not isinstance(item, dict):
                continue
            kind = item.get("type")
            if kind == "text":
                text = item.get("text")
                if isinstance(text, str) and text:
                    parts.append({"type": "text", "text": text})
            elif kind == "thinking":
                text = item.get("thinking")
                if isinstance(text, str) and text:
                    parts.append({"type": "reasoning", "text": text})
            elif kind == "tool_use":
                tid = item.get("id")
                result = results.get(tid) if isinstance(tid, str) else None
                tpart = _tool_part(item, result)
                parts.append(tpart)
            elif kind == "tool_result":
                text = item.get("content")
                if isinstance(text, str) and text.strip():
                    parts.append({"type": "text", "text": text.strip()})
    message: dict[str, Any] = {"id": raw.get("id"), "role": role, "parts": parts}
    if isinstance(raw.get("ts"), (int, float)):
        message["time"] = {"created": raw["ts"]}
    return message


def _as_int(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value)
    return None


def _tokens_from_usage(usage: Any) -> dict[str, int] | None:
    if not isinstance(usage, dict):
        return None
    input_tokens = _as_int(usage.get("inputTokens"))
    output_tokens = _as_int(usage.get("outputTokens"))
    cache_read = _as_int(usage.get("cacheReadTokens"))
    cache_write = _as_int(usage.get("cacheWriteTokens"))
    found = any(v is not None for v in (input_tokens, output_tokens, cache_read, cache_write))
    if not found:
        return None
    tokens: dict[str, int] = {}
    if input_tokens is not None:
        tokens["input"] = input_tokens
    if output_tokens is not None:
        tokens["output"] = output_tokens
    if cache_read is not None:
        tokens["cache.read"] = cache_read
    if cache_write is not None:
        tokens["cache.write"] = cache_write
    # Report only the tokens we can verify; never invent a reasoning count.
    return tokens or None


def _session_meta(session_id: str, *, db_path: Path | None = None) -> dict[str, Any]:
    row = _session_meta_row(session_id, db_path=db_path) or {}
    meta_raw = row.get("metadata_json")
    meta: dict[str, Any] = {}
    if isinstance(meta_raw, str) and meta_raw.strip():
        try:
            parsed = json.loads(meta_raw)
        except json.JSONDecodeError:
            parsed = None
        if isinstance(parsed, dict):
            meta = parsed
    sj = _session_json_path(session_id, db_path=db_path)
    if sj and sj.exists():
        try:
            data = json.loads(sj.read_text(encoding="utf-8", errors="replace"))
        except (OSError, json.JSONDecodeError):
            data = None
        if isinstance(data, dict):
            extra = data.get("metadata")
            if isinstance(extra, dict):
                merged = dict(extra)
                merged.update(meta)
                meta = merged
            for key in ("provider", "model", "cwd", "workspace_root", "prompt", "title"):
                if key not in row and isinstance(data.get(key), str):
                    row[key] = data.get(key)
    return {"row": row, "meta": meta}


def _session_meta_row(session_id: str, *, db_path: Path | None = None) -> dict[str, Any] | None:
    """Low-level row fetch: returns the raw DB row dict keyed by column name."""
    path = db_path or _sessions_db()
    con = _connect(path)
    if con is None:
        return None
    try:
        columns = _table_columns(con, "sessions")
        if not columns or "session_id" not in columns:
            return None
        row = con.execute(
            "SELECT * FROM sessions WHERE session_id = ? LIMIT 1",
            (session_id,),
        ).fetchone()
        if row is None:
            return None
        return _row_dict(row, columns)
    except sqlite3.Error:
        return None
    finally:
        con.close()


def _session_raw(session_id: str, *, db_path: Path | None = None) -> dict[str, Any] | None:
    info = _session_meta(session_id, db_path=db_path)
    row = info["row"]
    meta = info["meta"]
    if not row and not meta and _messages_path(session_id, db_path=db_path) is None:
        return None
    title = meta.get("title") if isinstance(meta.get("title"), str) else None
    prompt = row.get("prompt")
    if not title and isinstance(prompt, str) and prompt.strip():
        title = prompt.strip()[:120]
    updated = _session_updated_ms(row, session_id=session_id)
    raw: dict[str, Any] = {
        "id": session_id,
        "title": title,
        "time": {"created": updated, "updated": updated},
    }
    cwd = row.get("cwd")
    if isinstance(cwd, str) and cwd.strip():
        raw["directory"] = canonical(cwd)
    for key in ("provider", "model", "status", "source"):
        value = row.get(key)
        if isinstance(value, str) and value:
            raw[key] = value
    tokens = _tokens_from_usage(meta.get("aggregateUsage")) or _tokens_from_usage(meta.get("usage"))
    if tokens:
        raw["tokens"] = tokens
    return raw


def canonical(p: str) -> str:
    return os.path.normpath(p)


def _session_updated_ms(row: dict[str, Any], *, session_id: str) -> int:
    for key in ("updated_at", "ended_at", "started_at"):
        raw = row.get(key)
        if isinstance(raw, str) and raw.strip():
            try:
                dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
                return int(dt.timestamp() * 1000)
            except ValueError:
                pass
    for p in (_messages_path(session_id), _session_json_path(session_id)):
        if p and p.exists():
            try:
                return int(p.stat().st_mtime * 1000)
            except OSError:
                continue
    return 0


def _tokens_count_from_usage(usage: Any) -> int | None:
    """Return total input+output+cache tokens as a single integer, or None."""
    if not isinstance(usage, dict):
        return None
    input_tok = _as_int(usage.get("inputTokens"))
    output_tok = _as_int(usage.get("outputTokens"))
    cache_read = _as_int(usage.get("cacheReadTokens"))
    cache_write = _as_int(usage.get("cacheWriteTokens"))
    found = any(v is not None for v in (input_tok, output_tok, cache_read, cache_write))
    if not found:
        return None
    total = 0
    if input_tok is not None:
        total += input_tok
    if output_tok is not None:
        total += output_tok
    if cache_read is not None:
        total += cache_read
    if cache_write is not None:
        total += cache_write
    return total or None


class ClineClient:
    """Harness client that drives the Cline CLI in headless JSON mode.

    Matches the ``HarnessClient`` protocol from ``curator/harness.py``.
    """

    def __init__(self) -> None:
        # Session id -> RunHandle for the runs this client started, so
        # interrupt_session can end a real process group instead of guessing
        # from a database row.
        self._live_procs: dict[str, RunHandle] = {}
        self._latest_handle: RunHandle | None = None

    def _register_run(self, session_id: str | None, handle: RunHandle) -> None:
        sid = str(session_id or "").strip()
        key = sid or f"pid:{handle.proc.pid}"
        self._live_procs[key] = handle
        if not sid:
            # A run Cline names itself; remember it so a later interrupt of the
            # newest session id can still find the process (see _find_handle).
            self._latest_handle = handle
        self._prune_finished()

    def _prune_finished(self) -> None:
        for key, handle in list(self._live_procs.items()):
            if handle.proc.poll() is not None:
                del self._live_procs[key]

    def _find_handle(self, session_id: str) -> RunHandle | None:
        self._prune_finished()
        sid = str(session_id or "").strip()
        handle = self._live_procs.get(sid)
        if handle is None and self._latest_handle is not None:
            # The run was started without a known session id; Cline assigns its
            # own. The newest process this client started is the only candidate.
            handle = self._latest_handle
            if handle.proc.poll() is not None:
                return None
        return handle

    # ------------------------------------------------------------------
    # Protocol methods
    # ------------------------------------------------------------------

    def api_get(self, path: str, *, cwd: str) -> Any:
        """Cline does not expose an OpenCode-compatible HTTP API."""
        _ = (path, cwd)
        raise NotImplementedError("Cline does not expose an OpenCode-compatible HTTP API")

    def api_post(self, path: str, *, cwd: str) -> Any:
        """Cline does not expose an OpenCode-compatible HTTP API."""
        _ = (path, cwd)
        raise NotImplementedError("Cline does not expose an OpenCode-compatible HTTP API")

    def list_sessions(self, *, cwd: str = "") -> list[dict[str, Any]]:
        """List Cline sessions from the verified sessions.db registry.

        Reads from ``<data>/db/sessions.db`` table ``sessions`` and returns
        each session as a dict with ``id``, ``title``, ``time``, ``directory``,
        ``provider``, ``model``, and ``tokens``.
        """
        db_path = _sessions_db()
        con = _connect(db_path)
        if con is None:
            return []
        try:
            columns = _table_columns(con, "sessions")
            if not columns or "session_id" not in columns:
                return []
            rows = con.execute(
                "SELECT session_id FROM sessions ORDER BY COALESCE(updated_at, ended_at, started_at) DESC"
            ).fetchall()
        except sqlite3.Error:
            return []
        finally:
            con.close()
        sessions: list[dict[str, Any]] = []
        for row in rows:
            sid = row["session_id"]
            if not isinstance(sid, str) or not sid:
                continue
            raw = _session_raw(sid, db_path=db_path)
            if raw is not None:
                sessions.append(raw)
        sessions.sort(key=lambda s: s.get("time", {}).get("updated", 0), reverse=True)
        return sessions

    def session_detail(self, session_id: str, *, cwd: str = "") -> dict[str, Any] | None:
        """Return session detail dict matching the protocol shape.

        The returned dict contains ``id``, ``title``, ``time``, ``directory``,
        ``provider``, ``model``, ``tokens``, and ``messages`` (converted to
        harness message-shape parts).
        """
        raw = _session_raw(session_id)
        if raw is None:
            return None
        # Convert messages to harness shape.
        messages = _read_messages_file(session_id)
        converted = [_convert_message(m) for m in messages]
        # Build the detail dict.
        detail: dict[str, Any] = {
            "id": raw.get("id"),
            "title": raw.get("title"),
            "time": raw.get("time"),
            "directory": raw.get("directory"),
            "provider": raw.get("provider"),
            "model": raw.get("model"),
            "messages": converted,
        }
        # Tokens: prefer aggregateUsage, then usage, then None.
        meta = _session_meta(session_id).get("meta", {})
        tokens = _tokens_from_usage(meta.get("aggregateUsage")) or _tokens_from_usage(meta.get("usage"))
        if tokens:
            detail["tokens"] = tokens
        else:
            # If no usage metadata is present, report None rather than 0.
            detail["tokens"] = None
        return detail

    def last_message(self, session_id: str, *, cwd: str = "") -> dict[str, Any] | None:
        """Return the last *assistant* message in the harness message shape.

        The shape is ``{"id": str, "role": str, "parts": [{"type": str, ...}, ...]}``.
        Returns ``None`` when no message is available (never returns ``0`` or a
        bare string).
        """
        messages = _read_messages_file(session_id)
        if not messages:
            return None
        # Find the last assistant message.
        for raw in reversed(messages):
            if raw.get("role") != "assistant":
                continue
            text = _text_from_content(raw.get("content"))
            if text:
                return {"id": raw.get("id"), "role": raw["role"], "parts": [{"type": "text", "text": text}]}
        # No assistant message with text found.
        return None

    def recent_messages(self, session_id: str, *, cwd: str = "", limit: int = 40) -> list[dict[str, Any]]:
        """Return up to *limit* messages from the end of the session.

        The shape of each entry is ``{"id": str, "role": str, "parts": [{"type": str, ...}, ...]}``.
        """
        messages = _read_messages_file(session_id)
        if not messages:
            return []
        start = max(0, len(messages) - limit)
        return [_convert_message(m) for m in messages[start:]]

    def all_messages(self, session_id: str, *, cwd: str = "") -> list[dict[str, Any]]:
        """Return all messages in the harness message shape.

        The shape is ``{"id": str, "role": str, "parts": [{"type": str, ...}, ...]}``.
        Returns an empty list when no messages are available (never returns ``None``).
        """
        _ = cwd
        return [_convert_message(m) for m in _read_messages_file(session_id)]

    def session_tokens(self, session_id: str, *, cwd: str = "") -> int | None:
        """Total token count for *session_id*: input+output+cache tokens.

        Returns ``None`` when unknown (never ``0``).
        """
        _ = cwd
        meta = _session_meta(session_id).get("meta", {})
        tokens = _tokens_from_usage(meta.get("aggregateUsage")) or _tokens_from_usage(
            meta.get("usage")
        )
        if not tokens:
            return None
        return sum(tokens.values())

    def compacted_copy(
        self, session_id: str, model: str = "", *, cwd: str = "", timeout: float = 240.0
    ) -> str:
        """Cline has no verified scriptable "compact this session" operation."""
        _ = session_id, model, cwd, timeout
        return ""

    def running_background_shells(self, session_id: str, *, cwd: str) -> list[dict[str, Any]]:
        """Cline headless runs are one process; no OpenCode-style background shells."""
        _ = session_id, cwd
        return []

    def interrupt_session(self, session_id: str, *, cwd: str) -> bool:
        """End the process group of the run this client started for *session_id*.

        Cline has no RPC abort channel for headless JSON mode, so the stop is
        the process group of the client process ``run()`` launched (kept here in
        a session id -> process registry). True is returned only when the run's
        process was still alive and a termination signal was really delivered to
        its process group; False when this client never started that session's
        process or the process had already exited (the caller then terminates
        the RunHandle it holds).
        """
        _ = cwd
        handle = self._find_handle(session_id)
        if handle is None:
            return False
        if handle.proc.poll() is not None:
            return False
        group = handle.pgid or handle.proc.pid
        sent = False
        for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGKILL):
            try:
                os.killpg(group, sig)
                sent = True
            except (ProcessLookupError, PermissionError, OSError):
                break
            try:
                handle.proc.wait(timeout=2.0)
                break
            except subprocess.TimeoutExpired:
                continue
        return sent

    def delete_session(self, session_id: str, *, cwd: str) -> bool:
        """Remove a Cline session from the registry and filesystem.

        Returns ``True`` when at least one file was removed.
        """
        row = _load_session_row(session_id) or {}
        removed = False
        for key in ("messages_path", "transcript_path", "hook_path"):
            val = row.get(key)
            if isinstance(val, str) and val.strip():
                p = Path(val)
                if p.exists():
                    try:
                        p.unlink()
                        removed = True
                    except OSError:
                        pass
        session_dir = default_data_dir() / "sessions" / session_id
        if session_dir.exists():
            for p in sorted(session_dir.rglob("*"), reverse=True):
                try:
                    if p.is_file() or p.is_symlink():
                        p.unlink()
                        removed = True
                    elif p.is_dir():
                        p.rmdir()
                        removed = True
                except OSError:
                    pass
            try:
                session_dir.rmdir()
                removed = True
            except OSError:
                pass
        # Remove the db row so the session disappears from listings.
        db_path = _sessions_db()
        if db_path.exists():
            try:
                con = sqlite3.connect(str(db_path), timeout=1.0)
            except (sqlite3.Error, OSError):
                con = None
            if con is not None:
                try:
                    con.execute("DELETE FROM sessions WHERE session_id = ?", (session_id,))
                    con.commit()
                    removed = True
                except sqlite3.Error:
                    pass
                finally:
                    con.close()
        return removed

    def probe(
        self,
        model: str,
        prompt: str,
        *,
        cwd: str,
        timeout: float,
        session_id: str | None = None,
    ) -> CommandResult:
        """Run a one-shot Cline headless call and return a CommandResult.

        The ``prompt`` is passed on stdin so it never appears in argv.
        """
        argv = [_cline_bin(), "--json"]
        if session_id:
            argv.extend(["--id", session_id])
        provider, model_id = _split_model(model)
        if provider:
            argv.extend(["-P", provider])
        if model_id:
            argv.extend(["-m", model_id])
        if timeout and timeout > 0:
            argv.extend(["-t", str(int(timeout))])
        argv.extend(["-c", cwd])
        # Pass the prompt on stdin.
        return subprocess_runner(
            argv,
            cwd=cwd,
            timeout=timeout,
            stdin_text=prompt,
            env=_cline_env(),
        )

    def run(
        self,
        model: str,
        prompt: str,
        *,
        cwd: str,
        log_path: str | None = None,
        session_id: str | None = None,
    ) -> RunHandle:
        """Run Cline in headless JSON mode and return a RunHandle-like object.

        The prompt is passed on stdin so it is not exposed in argv. The process
        exits when its turn finishes; the supervisor is responsible for timeout.
        """
        lhs = Path(log_path) if log_path else None
        lhs.parent.mkdir(parents=True, exist_ok=True) if lhs else None
        argv = [_cline_bin(), "--json"]
        if session_id:
            argv.extend(["--id", session_id])
        provider, model_id = _split_model(model)
        if provider:
            argv.extend(["-P", provider])
        if model_id:
            argv.extend(["-m", model_id])
        argv.extend(["-c", cwd])
        # Pass the prompt on stdin; pipe stdout to the log file.
        try:
            lhs_open = lhs.open("ab") if lhs else None
            proc = subprocess.Popen(
                argv,
                cwd=cwd,
                stdin=subprocess.PIPE,
                stdout=lhs_open,
                stderr=subprocess.STDOUT,
                env=_cline_env(),
                start_new_session=True,
            )
        except Exception:
            if lhs_open is not None:
                lhs_open.close()
            raise
        # Write the prompt to the process stdin and close it.
        try:
            if proc.stdin is not None:
                proc.stdin.write(prompt.encode("utf-8"))
                proc.stdin.close()
        except (BrokenPipeError, OSError):
            pass
        # Close our copy of the log handle; the process keeps it open.
        with contextlib.suppress(OSError):
            lhs_open.close()
        handle = RunHandle(proc=proc, log_path=str(lhs) if lhs else None)
        self._register_run(session_id, handle)
        return handle

    def sessions_in_worktree(self, worktree: str, *, cwd: str | None = None) -> list[dict[str, Any]]:
        """List sessions whose canonical directory matches *worktree*."""
        wanted = canonical(worktree)
        all_sessions = self.list_sessions(cwd=(cwd or "") or "")
        matches = [
            s for s in all_sessions
            if canonical(str(s.get("directory") or "")) == wanted
        ]
        return matches

    # ------------------------------------------------------------------
    # Helper used by the protocol methods above.
    # ------------------------------------------------------------------

    def _session_tokens_from_meta(self, meta: dict[str, Any]) -> dict[str, int] | None:
        """Extract token counts from the Cline session metadata dict.

        Returns a dict with some of ``input``, ``output``, ``cache.read``,
        ``cache.write`` keys whose values are the verified integer counts.
        Missing keys are simply absent; the count is never ``0`` when unreported.
        """
        if not isinstance(meta, dict):
            return None
        input_tok = _as_int(meta.get("inputTokens"))
        output_tok = _as_int(meta.get("outputTokens"))
        cache_read = _as_int(meta.get("cacheReadTokens"))
        cache_write = _as_int(meta.get("cacheWriteTokens"))
        found = any(v is not None for v in (input_tok, output_tok, cache_read, cache_write))
        if not found:
            return None
        tokens: dict[str, int] = {}
        if input_tok is not None:
            tokens["input"] = input_tok
        if output_tok is not None:
            tokens["output"] = output_tok
        if cache_read is not None:
            tokens["cache.read"] = cache_read
        if cache_write is not None:
            tokens["cache.write"] = cache_write
        return tokens or None
