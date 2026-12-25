"""Real Cline harness client.

This drives the local ``cline`` CLI (3.x) in headless JSON mode. It does not
reuse PI's RPC transport. Verified against cline@3.0.77:

- Headless run: ``cline --json [--provider P] [--model M] [-c CWD] [-t SEC] "prompt"``
  (or the prompt on stdin). ``--json`` streams NDJSON events to stdout.
- Resume the same session: add ``--id <session-id>``.
- Stop: terminate the process (SIGINT/SIGTERM escalation via RunHandle).
- Session registry: ``<data>/db/sessions.db`` table ``sessions``.
- Session messages: ``<data>/sessions/<session_id>/<session_id>.messages.json``
  (path also recorded in the session row / session json).

Keys come from Cline's own environment or config (for example
``OPENROUTER_API_KEY``, ``ANTHROPIC_API_KEY``, ``CLINE_API_KEY``, or
``cline auth ...`` stored config). Curator never passes a key on the command
line and never logs one.
"""

from __future__ import annotations

import json
import os
import sqlite3
import subprocess
import time
from pathlib import Path
from typing import Any

from .harness import (
    CommandResult,
    RunHandle,
    canonical,
    newest_session,
    session_updated,
    subprocess_runner,
)

CLINE_BIN = os.environ.get("CLINE_BIN", "cline")
DEFAULT_TIMEOUT_S = 1800


def _cline_bin() -> str:
    """Cline binary, read at call time so tests and deployments can override."""
    raw = (os.environ.get("CLINE_BIN") or "").strip()
    return raw or "cline"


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
    # Non-interactive runs in a worktree need the workspace trusted.
    env.setdefault("CLINE_TRUST_WORKSPACE", "1")
    # Keep file logging quiet by default; the run log captures stdout.
    env.setdefault("CLINE_LOG_ENABLED", "0")
    return env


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


def _connect(db_path: Path) -> sqlite3.Connection | None:
    if not db_path.exists():
        return None
    try:
        con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=1.0)
    except (sqlite3.Error, OSError):
        return None
    con.row_factory = sqlite3.Row
    return con


def _table_columns(con: sqlite3.Connection, table: str) -> set[str]:
    try:
        rows = con.execute(f"PRAGMA table_info({table})").fetchall()
    except sqlite3.Error:
        return set()
    return {str(row["name"]) for row in rows if row["name"] is not None}


def _row_dict(row: sqlite3.Row, columns: set[str]) -> dict[str, Any]:
    return {name: row[name] for name in columns if name in row.keys()}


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
    row = _load_session_row(session_id, db_path=db_path)
    if row:
        for key in ("session_json_path",):
            raw = row.get(key)
            if isinstance(raw, str) and raw.strip():
                p = Path(raw)
                if p.exists():
                    return p
    # Conventional location: <data>/sessions/<id>/<id>.json
    candidate = _data_dir() / "sessions" / session_id / f"{session_id}.json"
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
    # Session json may record the messages path.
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
    candidate = _data_dir() / "sessions" / session_id / f"{session_id}.messages.json"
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
    if isinstance(name, str) and name:
        state["tool"] = name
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
    return {"type": "tool", "state": state}


def _convert_message(raw: dict[str, Any]) -> dict[str, Any]:
    role = raw.get("role") if isinstance(raw.get("role"), str) else "assistant"
    parts: list[dict[str, Any]] = []
    content = raw.get("content")
    # Index tool results by tool_use_id for pairing.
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
                parts.append(_tool_part(item, result))
            elif kind == "tool_result":
                # Represent standalone tool results as text so the watchdog sees output.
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
    # Cline usage fields (verified): inputTokens, outputTokens, cacheReadTokens,
    # cacheWriteTokens, totalCost. Reasoning tokens are not exposed separately.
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
    # No reasoning/cache breakdown beyond these fields; leave missing keys absent.
    return tokens or None


def _session_meta(session_id: str, *, db_path: Path | None = None) -> dict[str, Any]:
    row = _load_session_row(session_id, db_path=db_path) or {}
    meta_raw = row.get("metadata_json")
    meta: dict[str, Any] = {}
    if isinstance(meta_raw, str) and meta_raw.strip():
        try:
            parsed = json.loads(meta_raw)
        except json.JSONDecodeError:
            parsed = None
        if isinstance(parsed, dict):
            meta = parsed
    # Merge session json metadata if present.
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


def _session_updated_ms(row: dict[str, Any], *, session_id: str) -> int:
    for key in ("updated_at", "ended_at", "started_at"):
        raw = row.get(key)
        if isinstance(raw, str) and raw.strip():
            # ISO timestamps sort lexically but session_updated expects ms; parse simply.
            try:
                from datetime import datetime, timezone

                dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
                return int(dt.timestamp() * 1000)
            except ValueError:
                pass
    # Fall back to file mtime.
    for p in (_messages_path(session_id), _session_json_path(session_id)):
        if p and p.exists():
            try:
                return int(p.stat().st_mtime * 1000)
            except OSError:
                continue
    return 0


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
    usage = _tokens_from_usage(meta.get("aggregateUsage")) or _tokens_from_usage(meta.get("usage"))
    if usage:
        raw["tokens"] = usage
    return raw


class ClineClient:
    """Harness client that drives the Cline CLI in headless JSON mode."""

    def api_get(self, path: str, *, timeout: float = 30.0) -> Any:
        _ = (path, timeout)
        raise NotImplementedError("Cline does not expose an OpenCode-compatible HTTP API")

    def api_post(self, path: str, body: dict[str, Any], *, timeout: float = 30.0) -> Any:
        _ = (path, body, timeout)
        raise NotImplementedError("Cline does not expose an OpenCode-compatible HTTP API")

    def list_sessions(self) -> list[dict[str, Any]]:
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
        sessions.sort(key=session_updated, reverse=True)
        return sessions

    def session_detail(self, session_id: str) -> dict[str, Any] | None:
        raw = _session_raw(session_id)
        if raw is None:
            return None
        detail = dict(raw)
        messages = self.recent_messages(session_id, limit=40)
        detail["messages"] = messages
        # Expose tokens in the shape pricing.extract_session_tokens expects.
        info = _session_meta(session_id)
        tokens = _tokens_from_usage(info["meta"].get("aggregateUsage")) or _tokens_from_usage(
            info["meta"].get("usage")
        )
        if tokens:
            detail["tokens"] = tokens
        return detail

    def session_messages(self, session_id: str) -> list[dict[str, Any]]:
        return [_convert_message(m) for m in _read_messages_file(session_id)]

    def last_message(self, session_id: str) -> str | None:
        messages = _read_messages_file(session_id)
        for raw in reversed(messages):
            role = raw.get("role")
            if role not in (None, "assistant"):
                continue
            text = _text_from_content(raw.get("content"))
            if text:
                return text
        # Fall back to final run_result text stored in no file? No: prefer unknown
        # over guessing. But we can also look at session metadata title/summary.
        info = _session_meta(session_id)
        meta = info["meta"]
        # No reliable final-text field in metadata; return None when absent.
        _ = meta
        return None

    def recent_messages(self, session_id: str, *, limit: int = 6) -> list[dict[str, Any]]:
        messages = self.session_messages(session_id)
        if limit <= 0:
            return []
        return messages[-limit:]

    def all_messages(self, session_id: str) -> list[dict[str, Any]]:
        return self.session_messages(session_id)

    def running_background_shells(self, session_id: str) -> list[dict[str, Any]]:
        _ = session_id
        # Cline headless runs are one process; no OpenCode-style background shell API.
        return []

    def interrupt_session(self, session_id: str) -> None:
        # No running-session RPC. The supervisor stops a job by terminating the
        # RunHandle process group; interrupt_session is a best-effort no-op here.
        _ = session_id
        return None

    def delete_session(self, session_id: str) -> bool:
        row = _load_session_row(session_id) or {}
        removed = False
        # Remove session files first.
        for raw in (
            row.get("messages_path"),
            row.get("transcript_path"),
            row.get("hook_path"),
        ):
            if isinstance(raw, str) and raw.strip():
                p = Path(raw)
                if p.exists():
                    try:
                        p.unlink()
                        removed = True
                    except OSError:
                        pass
        session_dir = _data_dir() / "sessions" / session_id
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

    def session_tokens(self, session_id: str) -> dict[str, int] | None:
        info = _session_meta(session_id)
        tokens = _tokens_from_usage(info["meta"].get("aggregateUsage")) or _tokens_from_usage(
            info["meta"].get("usage")
        )
        return tokens

    def compacted_copy(self, session_id: str) -> str:
        _ = session_id
        # Cline has no verified scriptable "compact this session" operation.
        return ""

    def probe(
        self,
        model: str,
        prompt: str,
        *,
        cwd: str,
        timeout: int = 120,
        session_id: str | None = None,
    ) -> CommandResult:
        argv = cline_command(model=model, session_id=session_id or "", cwd=cwd, timeout_s=timeout)
        # Pass prompt on stdin to avoid argv length limits and keep it out of ps.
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
        log_path: Path,
        session_id: str | None = None,
    ) -> RunHandle:
        argv = cline_command(model=model, session_id=session_id or "", cwd=cwd, json_output=True)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_handle = log_path.open("ab")
        try:
            proc = subprocess.Popen(
                argv,
                cwd=cwd,
                stdin=subprocess.PIPE,
                stdout=log_handle,
                stderr=subprocess.STDOUT,
                env=_cline_env(),
                start_new_session=True,
            )
        except Exception:
            log_handle.close()
            raise
        try:
            if proc.stdin is not None:
                proc.stdin.write(prompt.encode("utf-8"))
                proc.stdin.close()
        except (BrokenPipeError, OSError):
            pass
        # The log handle stays open in the parent; RunHandle keeps proc/log_path.
        # Close our copy so the file can be rotated/replaced after process exit.
        log_handle.close()
        return RunHandle(proc=proc, log_path=log_path)

    def sessions_in_worktree(self, cwd: str, *, limit: int = 20) -> list[dict[str, Any]]:
        wanted = canonical(cwd)
        matches = [s for s in self.list_sessions() if canonical(str(s.get("directory") or "")) == wanted]
        return matches[: max(0, int(limit))]
