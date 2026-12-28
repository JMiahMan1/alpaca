"""Real Codex CLI harness client.

This drives the local ``codex`` CLI (OpenAI Codex) in headless JSON mode. It
does not reuse PI's or Cline's transport.

Verified against the installed ``codex exec --help`` output:

- Headless run: ``codex exec --json --sandbox workspace-write -C <folder>
  [--model MODEL] -`` with the prompt on stdin (``-``). ``--json`` prints
  events to stdout as JSONL; each line is one event object. The session id and
  token usage are read from those events. No ``--timeout`` flag exists;
  Curator ends the process at its own time limit.
- Resume the same session: ``codex exec resume <ID> --json -`` with the prompt
  on stdin. Shared options go before the word ``resume``.
- Sessions live under ``~/.codex/sessions/<year>/<month>/<day>/rollout-*.jsonl``;
  ``CODEX_SESSIONS_DIR`` overrides the search root.
- Signed in: ``~/.codex/auth.json``.

Keys come from Codex's own stored config (for example the credentials in
``~/.codex/auth.json``). Curator never passes a key on the command line and
never logs one.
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
DEFAULT_SESSIONS_DIR = Path.home() / ".codex" / "sessions"

#: Auth marker file: present when Codex is signed in.
DEFAULT_AUTH_FILE = Path.home() / ".codex" / "auth.json"


def _codex_binary_path() -> str:
    """Resolve the codex binary path from CODEX_BIN env or default."""
    raw = (os.environ.get("CODEX_BIN") or "").strip()
    return raw or "codex"


def _check_codex_installed() -> bool:
    """Check if the codex binary is installed and available in PATH."""
    return shutil.which(_codex_binary_path()) is not None


def _codex_auth_file() -> Path:
    """The sign-in marker path, resolved now so a changed HOME is honoured."""
    return Path.home() / ".codex" / "auth.json"


def _check_codex_signed_in() -> bool:
    """Check if Codex is signed in (auth file exists)."""
    return _codex_auth_file().is_file()


def _check_codex_availability() -> tuple[bool, str]:
    """Check installation and sign-in status.

    Returns:
        tuple of (is_available, plain_message)
        is_available is True when both checks pass.
        plain_message says "not installed", "not signed in", or "" when available.
    """
    if not _check_codex_installed():
        return (False, "not installed")
    if not _check_codex_signed_in():
        return (False, "not signed in")
    return (True, "")


def codex_command(
    *,
    model: str = "",
    session_id: str = "",
    cwd: str = "",
    resume: bool = False,
) -> list[str]:
    """Build the argv for one Codex headless run.

    The prompt is passed on stdin so it never appears in argv. The caller
    enforces the timeout (via subprocess_runner), so no timeout flag is emitted.
    """
    raw = (os.environ.get("CODEX_BIN") or "").strip()
    bin_name = raw or "codex"
    if resume and session_id:
        argv = [bin_name, "exec", "resume", str(session_id), "--json", "-"]
        if model:
            argv = [bin_name, "exec", "--model", model, "resume", str(session_id), "--json", "-"]
    else:
        argv = [bin_name, "exec", "--json", "--sandbox", "workspace-write", "-C", cwd]
        if model:
            argv.extend(["--model", model])
        argv.append("-")
    return argv


def _codex_env() -> dict[str, str]:
    env = dict(os.environ)
    env.setdefault("CODEX_DISABLE_NONESSENTIAL_TRAFFIC", "1")
    return env


def _sessions_dir() -> Path:
    raw = (os.environ.get("CODEX_SESSIONS_DIR") or "").strip()
    if raw:
        return Path(raw).expanduser()
    return DEFAULT_SESSIONS_DIR


def _session_path(session_id: str) -> Path:
    sid = str(session_id or "").strip()
    sessions_root = _sessions_dir()
    # Sessions live under <sessions>/<year>/<month>/<day>/rollout-*.jsonl
    for root in sessions_root.rglob(f"rollout-*{sid}*.jsonl"):
        return root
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
    """Read the session header from either the stream-json events or a rollout file.

    A recorded rollout row is ``session_meta``/``turn_context`` with the values
    inside ``payload``; the stream-json events put them at the top level.
    """
    draft = {"id": "", "cwd": "", "model": "", "started": ""}
    for item in items:
        kind = item.get("type")
        payload = item.get("payload")
        payload = payload if isinstance(payload, dict) else {}
        if kind in ("session", "thread", "system_message"):
            return item
        if kind == "thread.started":
            # Stream-json thread start event carries thread_id/cwd.
            return {
                "id": item.get("thread_id") or item.get("id") or "",
                "cwd": item.get("cwd") or "",
                "model": item.get("model") or "",
            }
        if kind == "session_meta":
            for key in ("id", "session_id", "thread_id"):
                val = payload.get(key) if payload.get(key) is not None else item.get(key)
                if isinstance(val, str) and val.strip() and not draft["id"]:
                    draft["id"] = val
            for key in ("cwd", "directory"):
                val = payload.get(key) if payload.get(key) is not None else item.get(key)
                if isinstance(val, str) and val.strip() and not draft["cwd"]:
                    draft["cwd"] = val
            for key in ("model", "model_provider"):
                val = payload.get(key) if payload.get(key) is not None else item.get(key)
                if isinstance(val, str) and val.strip() and key == "model" and not draft["model"]:
                    draft["model"] = val
            raw = payload.get("timestamp") or item.get("timestamp")
            if isinstance(raw, str) and raw.strip() and not draft["started"]:
                draft["started"] = raw
        elif kind == "turn_context" and not draft["model"]:
            val = payload.get("model") or item.get("model")
            if isinstance(val, str) and val.strip():
                draft["model"] = val
    if draft["id"] or draft["cwd"] or draft["model"]:
        return {key: value for key, value in draft.items() if value}
    return {}


def _tokens_from_event(event: dict[str, Any]) -> dict[str, int] | None:
    payload = event.get("payload")
    payload = payload if isinstance(payload, dict) else {}
    # Real rollout format: event_msg with type=token_count has nested info
    if payload.get("type") == "token_count":
        info = payload.get("info") or {}
        usage = info.get("total_token_usage") or info.get("last_token_usage") or {}
    else:
        usage = (
            event.get("usage")
            or event.get("tokens")
            or payload.get("usage")
            or payload.get("tokens")
            or payload.get("info")
            or {}
        )
    if not isinstance(usage, dict):
        usage = {}
    found: dict[str, int] = {}
    for key in ("inputTokens", "input_tokens", "input", "prompt_tokens"):
        val = usage.get(key)
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            found["input"] = int(val)
            break
    for key in ("outputTokens", "output_tokens", "output", "completion_tokens"):
        val = usage.get(key)
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            found["output"] = int(val)
            break
    return found or None


def _session_updated_ms(items: list[dict[str, Any]], session_id: str) -> int:
    best = 0
    for item in items:
        payload = item.get("payload")
        payload = payload if isinstance(payload, dict) else {}
        for key in ("timestamp", "ts", "time", "updated_at", "created_at"):
            raw = item.get(key)
            if raw is None:
                raw = payload.get(key)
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


def _session_id_from_event(item: dict[str, Any]) -> str | None:
    payload = item.get("payload")
    payload = payload if isinstance(payload, dict) else {}
    for key in ("id", "session_id", "sessionId", "thread_id", "threadId", "conversation_id"):
        val = item.get(key)
        if not (isinstance(val, str) and val.strip()):
            val = payload.get(key)
        if isinstance(val, str) and val.strip():
            return val
    return None


def _text_parts(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    parts: list[dict[str, Any]] = []
    for item in items:
        kind = item.get("type")
        payload = item.get("payload")
        payload = payload if isinstance(payload, dict) else {}
        if kind == "message.delta":
            delta = item.get("delta")
            if isinstance(delta, dict):
                text = delta.get("text") or delta.get("message") or ""
                if isinstance(text, str) and text.strip():
                    parts.append({"type": "text", "text": text.strip()})
            continue
        if kind == "response_item":
            # A recorded rollout message row: role and content live in payload.
            if payload.get("type") != "message":
                continue
            role = str(payload.get("role") or "")
            if role not in ("user", "assistant"):
                continue
            content = payload.get("content")
            if isinstance(content, str) and content.strip():
                parts.append({"type": "text", "text": content.strip()})
            elif isinstance(content, list):
                for chunk in content:
                    if isinstance(chunk, dict):
                        text = chunk.get("text") or chunk.get("content")
                        if isinstance(text, str) and text.strip():
                            parts.append({"type": "text", "text": text.strip()})
            continue
        if kind not in ("message", "system_message"):
            continue
        content = item.get("content")
        if isinstance(content, str) and content.strip():
            parts.append({"type": "text", "text": content.strip()})
        elif isinstance(content, list):
            for chunk in content:
                if isinstance(chunk, dict):
                    text = chunk.get("text") or chunk.get("content")
                    if isinstance(text, str) and text.strip():
                        parts.append({"type": "text", "text": text.strip()})
    return parts


class CodexClient:
    """Harness client that drives the Codex CLI in headless JSON mode.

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
        """Codex does not expose an OpenCode-compatible HTTP API."""
        _ = (path, cwd)
        raise NotImplementedError("Codex does not expose an OpenCode-compatible HTTP API")

    def api_post(self, path: str, *, cwd: str) -> Any:
        """Codex does not expose an OpenCode-compatible HTTP API."""
        _ = (path, cwd)
        raise NotImplementedError("Codex does not expose an OpenCode-compatible HTTP API")

    def list_sessions(self, *, cwd: str = "") -> list[dict[str, Any]]:
        """List Codex sessions from their JSONL session files.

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
            session_id = str(_session_id_from_event(header) or path.stem or "").strip()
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
        session_id_out = str(_session_id_from_event(header) or session_id or "").strip()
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
            extracted = _message_to_parts(item)
            if extracted and extracted["role"] == "assistant":
                return {"id": item.get("id"), "role": "assistant", "parts": extracted["parts"]}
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
        """Return the last token_count row's cumulative total (input+output).

        A real rollout's ``event_msg`` token_count carries a running cumulative
        ``total_token_usage``, not a per-row delta, so summing every row would
        over-report the session size. The last token_count row wins.
        """
        _ = cwd
        items = _read_session_file(session_id)
        total = None
        for item in items:
            payload = item.get("payload")
            payload = payload if isinstance(payload, dict) else {}
            # A token_count row is either stream-json top-level type=token_count
            # or a real rollout event_msg with payload.type == token_count.
            if item.get("type") != "token_count" and payload.get("type") != "token_count":
                continue
            found = _tokens_from_event(item)
            if found:
                total = sum(found.values())
        return total

    def compacted_copy(
        self, session_id: str, model: str = "", *, cwd: str = "", timeout: float = 240.0
    ) -> str:
        """Codex has no verified scriptable "compact this session" operation."""
        _ = session_id, model, cwd, timeout
        return ""

    def running_background_shells(self, session_id: str, *, cwd: str) -> list[dict[str, Any]]:
        """Codex headless runs are one process; no OpenCode-style background shells."""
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
        """Remove a Codex session file from disk."""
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
        """Run a one-shot Codex headless call and return a CommandResult.

        The ``prompt`` is passed on stdin so it never appears in argv.
        Returns a plain CommandResult with exit code 1 when not installed or not signed in.
        """
        available, message = _check_codex_availability()
        if not available:
            return CommandResult([], 1, "", message)
        argv = codex_command(model=model, session_id=session_id, cwd=cwd, resume=bool(session_id))
        return subprocess_runner(
            argv,
            cwd=cwd,
            timeout=timeout,
            stdin_text=prompt,
            env=_codex_env(),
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
        """Run Codex in headless JSON mode and return a RunHandle.

        The prompt is passed on stdin so it is not exposed in argv. The process
        exits when its turn finishes; the supervisor is responsible for timeout.
        Raises RuntimeError with plain message when not installed or not signed in.
        """
        available, message = _check_codex_availability()
        if not available:
            raise RuntimeError(message)
        lhs = Path(log_path) if log_path else None
        lhs.parent.mkdir(parents=True, exist_ok=True) if lhs else None
        argv = codex_command(model=model, session_id=session_id, cwd=cwd, resume=bool(session_id))
        lhs_open = None
        try:
            lhs_open = lhs.open("ab") if lhs else None
            proc = subprocess.Popen(
                argv,
                cwd=cwd,
                stdin=subprocess.PIPE,
                stdout=lhs_open,
                stderr=subprocess.STDOUT,
                env=_codex_env(),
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
        wanted = canonical(worktree)
        all_sessions = self.list_sessions(cwd=(cwd or "") or "")
        return [
            s for s in all_sessions
            if s.get("directory") and canonical(str(s["directory"])) == wanted
        ]


def _message_to_parts(item: dict[str, Any]) -> dict[str, Any] | None:
    """Extract one message's role+text parts from a stream-json or rollout row.

    Real rollout rows are ``response_item`` with ``payload.type == "message"``
    and role/content inside ``payload``. Stream-json rows carry role/content at
    top level. Non-message rows (session_meta, turn_context, tool calls, ...) are
    skipped (return None).
    """
    kind = item.get("type")
    payload = item.get("payload")
    payload = payload if isinstance(payload, dict) else {}

    role = ""
    content = None
    if kind == "message.delta":
        # Streaming assistant delta (stream-json / fake CLI format).
        delta = item.get("delta")
        if isinstance(delta, dict):
            text = delta.get("text") or delta.get("message") or ""
            if isinstance(text, str) and text.strip():
                role = "assistant"
                content = text
            else:
                return None
        else:
            return None
    elif kind == "response_item":
        if payload.get("type") != "message":
            return None
        role = str(payload.get("role") or "")
        if role not in ("user", "assistant"):
            return None
        content = payload.get("content")
    elif kind in ("message", "system_message"):
        role = str(item.get("role") or "assistant")
        content = item.get("content")
    else:
        return None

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
    for key in ("timestamp", "ts", "time", "created_at"):
        raw = item.get(key)
        if raw is None:
            raw = payload.get(key)
        if isinstance(raw, (int, float)):
            message["time"] = {"created": int(raw)}
            break
    return message
