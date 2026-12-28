"""Real Claude Code harness client.

This drives the local ``claude`` CLI (Anthropic Claude Code) in headless mode.
It does not reuse PI's or Cline's transport.

Verified against the installed ``claude`` CLI help:

- Headless run: ``claude -p --output-format stream-json --verbose
  --permission-mode acceptEdits [--model MODEL] [--resume SESSION]`` with the
  prompt on stdin. ``--output-format stream-json`` emits NDJSON events to
  stdout; each line is one event object with a ``type`` field. The session id
  and token usage are read from those events. ``--stream-json`` and
  ``--timeout`` do not exist; Curator ends the process at its own time limit.
- Sessions live under ``~/.claude/projects/<folder with / as ->/<session
  id>.jsonl``; ``CLAUDE_SESSIONS_DIR`` overrides the search root.
- Signed in: ``~/.claude/.credentials.json``.

Keys come from Claude Code's own stored config (for example the OAuth
credentials in ``~/.claude/.credentials.json``). Curator never passes a key on
the command line and never logs one.
"""

from __future__ import annotations

import contextlib
import json
import os
import shutil
import signal
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Any

from .harness import CommandResult, RunHandle, canonical, subprocess_runner

#: Default directory holding per-session JSONL files.
DEFAULT_SESSIONS_DIR = Path.home() / ".claude" / "projects"

#: Auth marker file: present when Claude Code is signed in.
DEFAULT_AUTH_FILE = Path.home() / ".claude" / ".credentials.json"


def _claude_binary_path() -> str:
    """Resolve the claude binary path from CLAUDE_BIN env or default."""
    raw = (os.environ.get("CLAUDE_BIN") or "").strip()
    return raw or "claude"


def _claude_auth_file() -> Path:
    """The sign-in marker path, resolved now so a changed HOME is honoured."""
    return Path.home() / ".claude" / ".credentials.json"


def _check_claude_installed() -> bool:
    """Check if the claude binary is installed and available in PATH."""
    return shutil.which(_claude_binary_path()) is not None


def _check_claude_signed_in() -> bool:
    """Check if Claude Code is signed in (credentials file exists)."""
    return _claude_auth_file().is_file()


def claude_availability() -> tuple[bool, str]:
    """Check installation and sign-in before anything is spawned.

    Returns ``(available, message)``: ``message`` is ``"not installed"`` when
    the CLI is absent, ``"not signed in"`` when the credentials marker is
    missing, and ``""`` when the harness may run. Read from the exit status
    of ``shutil.which`` (which reports through its return value), never from
    a command's stdout.
    """
    if not _check_claude_installed():
        return (False, "not installed")
    if not _check_claude_signed_in():
        return (False, "not signed in")
    return (True, "")


def claude_command(
    *,
    model: str = "",
    session_id: str = "",
    cwd: str = "",
    timeout_s: int | None = None,
) -> list[str]:
    """Build the argv for one Claude Code headless run.

    The prompt is passed on stdin so it never appears in argv. The process
    is ended by Curator, not by a --timeout flag, so no --timeout is emitted.
    """
    raw = (os.environ.get("CLAUDE_BIN") or "").strip()
    bin_name = raw or "claude"
    argv = [bin_name, "-p", "--output-format", "stream-json", "--verbose",
           "--permission-mode", "acceptEdits"]
    if model:
        argv.extend(["--model", model])
    if session_id:
        argv.extend(["--resume", str(session_id)])
    return argv


def _claude_env() -> dict[str, str]:
    env = dict(os.environ)
    env.setdefault("CLAUDE_DISABLE_NONESSENTIAL_TRAFFIC", "1")
    return env


def _project_folder(cwd: str) -> str:
    """Folder under projects/ holding one session's JSONL.

    Claude Code stores sessions as ``<projects>/<folder with / as ->/<id>.jsonl``.
    """
    return (cwd or "").replace("/", "-")


def _sessions_dir() -> Path:
    raw = (os.environ.get("CLAUDE_SESSIONS_DIR") or "").strip()
    if raw:
        return Path(raw).expanduser()
    return DEFAULT_SESSIONS_DIR


def _session_path(session_id: str) -> Path:
    sid = str(session_id or "").strip()
    sessions_root = _sessions_dir()
    # Sessions live under <projects>/<project folder>/<id>.jsonl
    for root in sessions_root.rglob(f"{sid}.jsonl"):
        return root
    return sessions_root / f"{sid}.jsonl"


def _read_session_file(session_id: str) -> list[dict[str, Any]]:
    path = _session_path(session_id)
    if not path.exists():
        return []
    try:
        data = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return []
    items: list[dict[str, Any]] = []
    for line in data.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(item, dict):
            items.append(item)
    return items


def _session_header(items: list[dict[str, Any]]) -> dict[str, Any]:
    """Read the session header from stream-json events or a recorded session file.

    A recorded Claude session has no header row: the session id, cwd and model
    sit at the top level of the first ``user``/``assistant`` rows.
    """
    draft = {"id": "", "cwd": "", "model": ""}
    for item in items:
        if item.get("type") == "session":
            return item
        if item.get("type") == "system" and item.get("subtype") == "init":
            # Stream-json init event carries session_id/cwd/model.
            return {
                "id": item.get("session_id") or item.get("id") or "",
                "cwd": item.get("cwd") or "",
                "model": item.get("model") or "",
            }
        if item.get("type") not in ("user", "assistant"):
            continue
        if item.get("isSidechain"):
            continue
        if not draft["id"]:
            for key in ("sessionId", "session_id", "id", "conversationId", "conversation_id"):
                val = item.get(key)
                if isinstance(val, str) and val.strip():
                    draft["id"] = val
                    break
        if not draft["cwd"]:
            val = item.get("cwd")
            if isinstance(val, str) and val.strip():
                draft["cwd"] = val
        if not draft["model"]:
            msg = item.get("message")
            msg = msg if isinstance(msg, dict) else {}
            val = msg.get("model") or item.get("model")
            if isinstance(val, str) and val.strip():
                draft["model"] = val
    if draft["id"] or draft["cwd"] or draft["model"]:
        return {key: value for key, value in draft.items() if value}
    return {}


def _tokens_from_event(event: dict[str, Any]) -> dict[str, int] | None:
    usage = event.get("usage") or event.get("tokens") or {}
    if not isinstance(usage, dict):
        usage = {}
    found: dict[str, int] = {}
    for key in ("inputTokens", "input_tokens", "input"):
        val = usage.get(key)
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            found["input"] = int(val)
            break
    for key in ("outputTokens", "output_tokens", "output"):
        val = usage.get(key)
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            found["output"] = int(val)
            break
    return found or None


def _session_updated_ms(items: list[dict[str, Any]], session_id: str) -> int:
    best = 0
    for item in items:
        for key in ("timestamp", "ts", "time", "updated_at"):
            raw = item.get(key)
            if isinstance(raw, (int, float)):
                best = max(best, int(raw))
            elif isinstance(raw, str) and raw.strip():
                try:
                    dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
                    best = max(best, int(dt.timestamp() * 1000))
                except ValueError:
                    pass
    path = _session_path(session_id)
    with contextlib.suppress(OSError):
        best = max(best, int(path.stat().st_mtime * 1000))
    return best


def _text_parts(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    parts: list[dict[str, Any]] = []
    for item in items:
        content = None
        # Stream-json format: type == message or system_message
        if item.get("type") == "message":
            content = item.get("content")
        # Real rollout format: type == user or assistant with message.content
        elif item.get("type") in ("assistant", "user") and not item.get("isSidechain"):
            msg = item.get("message")
            if isinstance(msg, dict):
                content = msg.get("content")
        if content is None:
            continue
        if isinstance(content, str) and content.strip():
            parts.append({"type": "text", "text": content.strip()})
        elif isinstance(content, list):
            for chunk in content:
                if isinstance(chunk, dict):
                    text = chunk.get("text") or chunk.get("content")
                    if isinstance(text, str) and text.strip():
                        parts.append({"type": "text", "text": text.strip()})
    return parts


class ClaudeCodeClient:
    """Harness client that drives the Claude Code CLI in headless JSON mode.

    Matches the ``HarnessClient`` protocol from ``curator/harness.py``.
    """

    def __init__(self) -> None:
        # Session id -> RunHandle for the runs this client started, so
        # interrupt_session can end a real process group instead of guessing
        # from a database row.
        self._live_procs: dict[str, RunHandle] = {}

    def _register_run(self, session_id: str | None, handle: RunHandle) -> None:
        sid = str(session_id or "").strip()
        key = sid or f"pid:{handle.proc.pid}"
        self._live_procs[key] = handle
        self._prune_finished()

    def _prune_finished(self) -> None:
        for key, handle in list(self._live_procs.items()):
            if handle.proc.poll() is not None:
                del self._live_procs[key]

    def _find_handle(self, session_id: str) -> RunHandle | None:
        self._prune_finished()
        sid = str(session_id or "").strip()
        if not sid:
            return None
        handle = self._live_procs.get(sid)
        if handle is None or handle.proc.poll() is not None:
            return None
        return handle

    # ------------------------------------------------------------------
    # Protocol methods
    # ------------------------------------------------------------------

    def api_get(self, path: str, *, cwd: str) -> Any:
        """Claude Code does not expose an OpenCode-compatible HTTP API."""
        _ = (path, cwd)
        raise NotImplementedError("Claude Code does not expose an OpenCode-compatible HTTP API")

    def api_post(self, path: str, *, cwd: str) -> Any:
        """Claude Code does not expose an OpenCode-compatible HTTP API."""
        _ = (path, cwd)
        raise NotImplementedError("Claude Code does not expose an OpenCode-compatible HTTP API")

    def list_sessions(self, *, cwd: str = "") -> list[dict[str, Any]]:
        """List Claude Code sessions from their JSONL session files.

        Returns each session as a dict with ``id``, ``title``, ``time``,
        ``directory``, ``model``, and ``tokens``.
        """
        sessions_dir = _sessions_dir()
        if not sessions_dir.is_dir():
            return []
        sessions: list[dict[str, Any]] = []
        for path in sorted(sessions_dir.rglob("*.jsonl"), key=lambda p: p.stat().st_mtime, reverse=True):
            items = _read_session_file(path.stem)
            header = _session_header(items)
            session_id = str(header.get("id") or path.stem or "").strip()
            if not session_id:
                continue
            cwd = str(header.get("cwd") or "")
            model = str(header.get("model") or "")
            tokens = None
            for item in items:
                found = _tokens_from_event(item)
                if found:
                    tokens = found
            updated = _session_updated_ms(items, session_id)
            sessions.append(
                {
                    "id": session_id,
                    "title": "",
                    "time": {"created": updated, "updated": updated},
                    "directory": canonical(cwd) if cwd else "",
                    "provider": "",
                    "model": model,
                    "tokens": tokens,
                }
            )
        sessions.sort(key=lambda s: s.get("time", {}).get("updated", 0), reverse=True)
        return sessions

    def session_detail(self, session_id: str, *, cwd: str = "") -> dict[str, Any] | None:
        """Return session detail dict matching the harness message shape."""
        items = _read_session_file(session_id)
        if not items:
            return None
        header = _session_header(items)
        session_id_out = str(header.get("id") or session_id or "").strip()
        tokens = None
        for item in items:
            found = _tokens_from_event(item)
            if found:
                tokens = found
        detail: dict[str, Any] = {
            "id": session_id_out,
            "title": "",
            "time": {
                "created": _session_updated_ms(items, session_id_out),
                "updated": _session_updated_ms(items, session_id_out),
            },
            "directory": str(header.get("cwd") or ""),
            "provider": "",
            "model": str(header.get("model") or ""),
            "messages": _text_parts(items),
        }
        if tokens:
            detail["tokens"] = tokens
        else:
            detail["tokens"] = None
        return detail

    def last_message(self, session_id: str, *, cwd: str = "") -> dict[str, Any] | None:
        """Return the last assistant message in the harness message shape."""
        items = _read_session_file(session_id)
        for item in reversed(items):
            if item.get("type") == "assistant" and not item.get("isSidechain"):
                msg = item.get("message")
                if isinstance(msg, dict):
                    content = msg.get("content")
                    if isinstance(content, list):
                        chunks = []
                        for chunk in content:
                            if isinstance(chunk, dict):
                                t = chunk.get("text") or chunk.get("content")
                                if isinstance(t, str) and t.strip():
                                    chunks.append(t.strip())
                        text = "\n".join(chunks).strip()
                        if text:
                            return {"id": item.get("id"), "role": "assistant", "parts": [{"type": "text", "text": text}]}
                continue
            if item.get("type") != "message" or item.get("role") != "assistant":
                continue
            content = item.get("content")
            text = ""
            if isinstance(content, str):
                text = content.strip()
            elif isinstance(content, list):
                chunks = []
                for chunk in content:
                    if isinstance(chunk, dict):
                        t = chunk.get("text") or chunk.get("content")
                        if isinstance(t, str) and t.strip():
                            chunks.append(t.strip())
                text = "\n".join(chunks).strip()
            if text:
                return {"id": item.get("id"), "role": "assistant", "parts": [{"type": "text", "text": text}]}
        return None

    def recent_messages(self, session_id: str, *, cwd: str = "", limit: int = 40) -> list[dict[str, Any]]:
        items = _read_session_file(session_id)
        if not items:
            return []
        start = max(0, len(items) - limit)
        return [m for m in (_message_to_parts(item) for item in items[start:]) if m is not None]

    def all_messages(self, session_id: str, *, cwd: str = "") -> list[dict[str, Any]]:
        _ = cwd
        return [m for m in (_message_to_parts(item) for item in _read_session_file(session_id)) if m is not None]

    def session_tokens(self, session_id: str, *, cwd: str = "") -> int | None:
        _ = cwd
        items = _read_session_file(session_id)
        total = 0
        found_any = False
        for item in items:
            found = _tokens_from_event(item)
            if found:
                found_any = True
                total += sum(found.values())
        return total if found_any else None

    def compacted_copy(
        self, session_id: str, model: str = "", *, cwd: str = "", timeout: float = 240.0
    ) -> str:
        """Claude Code has no verified scriptable "compact this session" operation."""
        _ = session_id, model, cwd, timeout
        return ""

    def running_background_shells(self, session_id: str, *, cwd: str) -> list[dict[str, Any]]:
        """Claude Code headless runs are one process; no OpenCode-style background shells."""
        _ = session_id, cwd
        return []

    def interrupt_session(self, session_id: str, *, cwd: str) -> bool:
        """End the process group of the run this client started for *session_id*."""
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
        """Remove a Claude Code session file from disk."""
        _ = cwd
        path = _session_path(session_id)
        removed = False
        if path.exists():
            try:
                path.unlink()
                removed = True
            except OSError:
                pass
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
        """Run a one-shot Claude Code headless call and return a CommandResult.

        The ``prompt`` is passed on stdin so it never appears in argv.
        Returns a plain CommandResult with exit code 1 and a plain message
        ("not installed" or "not signed in") when the harness is unavailable,
        so the supervisor can hand the job to another harness instead of
        waiting for a crash or a hang.
        """
        available, message = claude_availability()
        if not available:
            return CommandResult([], 1, "", message)
        argv = claude_command(model=model, session_id=session_id, cwd=cwd)
        return subprocess_runner(
            argv,
            cwd=cwd,
            timeout=timeout,
            stdin_text=prompt,
            env=_claude_env(),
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
        """Run Claude Code in headless JSON mode and return a RunHandle.

        The prompt is passed on stdin so it is not exposed in argv. The process
        exits when its turn finishes; the supervisor is responsible for timeout.
        Raises RuntimeError with plain message when not installed or not signed in.
        """
        available, message = claude_availability()
        if not available:
            raise RuntimeError(message)
        lhs = Path(log_path) if log_path else None
        lhs.parent.mkdir(parents=True, exist_ok=True) if lhs else None
        argv = claude_command(model=model, session_id=session_id, cwd=cwd)
        lhs_open = None
        try:
            lhs_open = lhs.open("ab") if lhs else None
            proc = subprocess.Popen(
                argv,
                cwd=cwd,
                stdin=subprocess.PIPE,
                stdout=lhs_open,
                stderr=subprocess.STDOUT,
                env=_claude_env(),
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
        if lhs_open is not None:
            with contextlib.suppress(OSError):
                lhs_open.close()
        handle = RunHandle(proc, log_path=str(lhs) if lhs else None)
        self._register_run(session_id, handle)
        return handle

    def sessions_in_worktree(self, worktree: str, *, cwd: str | None = None) -> list[dict[str, Any]]:
        """List sessions whose canonical directory matches *worktree*."""
        wanted = os.path.normpath(worktree)
        all_sessions = self.list_sessions(cwd=(cwd or "") or "")
        return [
            s for s in all_sessions
            if os.path.normpath(str(s.get("directory") or "")) == wanted
        ]


def _message_to_parts(item: dict[str, Any]) -> dict[str, Any] | None:
    # Sidechain rows are not conversation messages.
    if item.get("isSidechain"):
        return None
    # Real session format: type == user|assistant with a nested message dict.
    msg = item.get("message")
    if isinstance(msg, dict):
        role = str(msg.get("role") or item.get("type") or "assistant")
        content = msg.get("content")
    else:
        role = str(item.get("role") or "assistant")
        content = item.get("content")
    parts: list[dict[str, Any]] = []
    if isinstance(content, str):
        if content.strip():
            parts.append({"type": "text", "text": content.strip()})
    elif isinstance(content, list):
        for chunk in content:
            if isinstance(chunk, dict):
                text = chunk.get("text") or chunk.get("content")
                if isinstance(text, str) and text.strip():
                    parts.append({"type": "text", "text": text.strip()})
    if not parts:
        return None
    message: dict[str, Any] = {"id": item.get("id"), "role": role, "parts": parts}
    for key in ("timestamp", "ts", "time"):
        raw = item.get(key)
        if isinstance(raw, (int, float)):
            message["time"] = {"created": int(raw)}
            break
    return message
