"""Persistent PI RPC transport (``pi --mode rpc`` over JSONL stdin/stdout).

A live PI session speaks one JSON command per line on stdin and emits JSONL
responses/events on stdout (docs/rpc.md in the installed PI package). This
module owns that subprocess: it writes commands, matches responses by ``id``,
streams events to observers/log sinks, and exposes the small command surface the
curator needs (prompt, steer, follow_up, abort, get_state/get_messages, session
and model controls).

The transport is thread-safe. It never logs secrets and never logs raw prompt
text; stderr is captured as bounded, redacted diagnostics. A dead or malformed
process fails pending requests cleanly so callers can fall back or retry.
"""

from __future__ import annotations

import contextlib
import json
import os
import signal
import subprocess
import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# Bounded diagnostics: enough to debug, never an unbounded secret sink.
MAX_STDERR_CHARS = 4000
MAX_LOG_LINE_CHARS = 32_000


def _redact_text(text: str) -> str:
    """Best-effort redaction for diagnostics (no secrets, no raw env dumps).

    The real secret redaction lives in curator.api; this local guard catches the
    obvious key/token shapes without importing heavy layers or leaking values.
    """
    import re

    out = str(text or "")
    # KEY=value / KEY: value for secret-looking names.
    out = re.sub(
        r"(?i)\b([A-Z0-9_]*(?:TOKEN|SECRET|PASSWORD|API[_-]?KEY|KEY|COOKIE)[A-Z0-9_]*)\s*[:=]\s*([^\s,;\"']+)",
        r"\1=<redacted>",
        out,
    )
    # Bearer tokens.
    out = re.sub(r"(?i)\bBearer\s+[A-Za-z0-9._\-]+", "Bearer <redacted>", out)
    return out


def _compact_json(obj: Any) -> str:
    return json.dumps(obj, separators=(",", ":"), ensure_ascii=False)


def _decode_line(line: str) -> dict[str, Any] | None:
    line = line.strip()
    if not line:
        return None
    try:
        row = json.loads(line)
    except json.JSONDecodeError:
        return None
    return row if isinstance(row, dict) else None


class PiRpcError(RuntimeError):
    """A transport/protocol error talking to a live PI RPC process."""


class PiRpcTimeout(PiRpcError):
    """A command did not receive a matching response in time."""


class PiRpcProcessExited(PiRpcError):
    """The PI RPC process exited before the command completed."""


@dataclass
class PiRpcEvent:
    """One JSON object read from PI stdout (response or event)."""

    raw: dict[str, Any]
    kind: str  # "response" | "event" | "other"


@dataclass
class _Pending:
    command: str
    future: FutureResult


class FutureResult:
    """Tiny waitable result (no asyncio dependency)."""

    def __init__(self) -> None:
        self._event = threading.Event()
        self._value: dict[str, Any] | None = None
        self._error: BaseException | None = None

    def set(self, value: dict[str, Any]) -> None:
        if self._event.is_set():
            return
        self._value = value
        self._event.set()

    def set_error(self, error: BaseException) -> None:
        if self._event.is_set():
            return
        self._error = error
        self._event.set()

    def wait(self, timeout: float | None = None) -> dict[str, Any]:
        if not self._event.wait(timeout=timeout):
            raise PiRpcTimeout(f"timed out waiting for PI RPC response after {timeout}s")
        if self._error is not None:
            raise self._error
        assert self._value is not None
        return self._value


def _format_log_row(row: dict[str, Any], raw_line: str) -> str:
    """Compact high-volume Pi RPC JSON rows before writing to the attempt log.

    Pi's ``message_update`` streaming event repeats the entire accumulated
    assistant message JSON on every token delta, and ``get_state`` /
    ``get_messages`` responses dump the full model catalog or session history,
    ballooning attempt logs to tens or hundreds of megabytes. Strip those
    redundant snapshots while keeping the event type, deltas, and errors intact.
    """
    kind = str(row.get("type") or "")
    if kind == "message_update":
        ame = row.get("assistantMessageEvent")
        compact_ame: dict[str, Any] = {}
        if isinstance(ame, dict):
            for key in ("type", "contentIndex", "reason", "error"):
                if key in ame and ame[key] is not None:
                    compact_ame[key] = ame[key]
            if "delta" in ame and ame["delta"] is not None:
                compact_ame["delta"] = str(ame["delta"])[:500]
        return json.dumps({"type": "message_update", "assistantMessageEvent": compact_ame}, ensure_ascii=True)
    if kind == "response" and str(row.get("command") or "") in ("get_state", "get_messages"):
        summary: dict[str, Any] = {
            "type": "response",
            "id": row.get("id"),
            "command": row.get("command"),
            "success": row.get("success"),
        }
        if row.get("error") is not None:
            summary["error"] = str(row["error"])[:500]
        return json.dumps(summary, ensure_ascii=True)
    return raw_line


def _is_error_retry_event(row: dict[str, Any]) -> bool:
    """True for PI RPC events that only report provider timeout/retry errors."""
    kind = str(row.get("type") or "")
    if kind == "auto_retry_start":
        return True
    if kind == "auto_retry_end" and row.get("success") is False:
        return True
    if kind in {"message_start", "message_end"}:
        msg = row.get("message")
        if isinstance(msg, dict) and msg.get("role") == "assistant":
            stop = str(msg.get("stopReason") or "")
            content = msg.get("content")
            empty = not content or (isinstance(content, list) and len(content) == 0)
            if stop in {"error", "aborted"} and empty:
                return True
    return False


@dataclass
class PiRpcSession:
    """One live ``pi --mode rpc`` process."""

    command: list[str]
    cwd: str
    proc: subprocess.Popen[str]
    log_path: str | None = None
    session_id: str | None = None
    session_file: str | None = None
    # Taken again by its holder: the message about an ended process reads the kept error output under it.
    _lock: threading.RLock = field(default_factory=threading.RLock, repr=False)
    _pending: dict[str, _Pending] = field(default_factory=dict, repr=False)
    _stop: threading.Event = field(default_factory=threading.Event, repr=False)
    _stdout_thread: threading.Thread | None = field(default=None, repr=False)
    _stderr_thread: threading.Thread | None = field(default=None, repr=False)
    _stderr_chunks: list[str] = field(default_factory=list, repr=False)
    _stderr_chars: int = 0
    _event_listeners: list[Callable[[dict[str, Any]], None]] = field(default_factory=list, repr=False)
    _last_activity: float = field(default_factory=time.time)
    _last_event: dict[str, Any] | None = None
    _closed: bool = False

    def start_reader(self) -> None:
        self._stdout_thread = threading.Thread(target=self._read_stdout, name="pi-rpc-stdout", daemon=True)
        self._stderr_thread = threading.Thread(target=self._read_stderr, name="pi-rpc-stderr", daemon=True)
        self._stdout_thread.start()
        self._stderr_thread.start()

    # --------------------------------------------------------------- properties
    @property
    def pid(self) -> int | None:
        return self.proc.pid

    def is_alive(self) -> bool:
        return self.proc.poll() is None

    def last_activity(self) -> float:
        with self._lock:
            return self._last_activity

    def last_event(self) -> dict[str, Any] | None:
        with self._lock:
            return dict(self._last_event) if isinstance(self._last_event, dict) else None

    def stderr_text(self) -> str:
        with self._lock:
            return "".join(self._stderr_chunks)

    # ---------------------------------------------------------------- listeners
    def add_event_listener(self, listener: Callable[[dict[str, Any]], None]) -> None:
        with self._lock:
            self._event_listeners.append(listener)

    def _emit_event(self, event: dict[str, Any]) -> None:
        listeners: list[Callable[[dict[str, Any]], None]]
        is_err = _is_error_retry_event(event)
        with self._lock:
            self._last_event = event
            if not is_err:
                self._last_activity = time.time()
            listeners = list(self._event_listeners)
        for listener in listeners:
            with contextlib.suppress(Exception):
                listener(event)

    # ------------------------------------------------------------------- io
    def _append_stderr(self, text: str) -> None:
        redacted = _redact_text(text)
        with self._lock:
            remaining = MAX_STDERR_CHARS - self._stderr_chars
            if remaining <= 0:
                return
            chunk = redacted[:remaining]
            self._stderr_chunks.append(chunk)
            self._stderr_chars += len(chunk)

    def _log_line(self, line: str) -> None:
        if not self.log_path:
            return
        try:
            data = line if len(line) <= MAX_LOG_LINE_CHARS else line[:MAX_LOG_LINE_CHARS] + "..."
            with open(self.log_path, "a", encoding="utf-8", errors="replace") as handle:
                handle.write(data)
                if not data.endswith("\n"):
                    handle.write("\n")
        except OSError:
            pass

    def _read_stderr(self) -> None:
        stream = self.proc.stderr
        if stream is None:
            return
        try:
            for line in stream:
                self._append_stderr(line)
                # Keep stderr in the log too for debugging, but bounded/redacted.
                self._log_line(_redact_text(line.rstrip("\n")))
        except Exception:
            pass

    def _read_stdout(self) -> None:
        stream = self.proc.stdout
        try:
            if stream is None:
                return
            for raw_line in stream:
                line = raw_line.rstrip("\n")
                row = _decode_line(line)
                if row is None:
                    # Malformed or non-JSON line: log raw line, do not kill transport.
                    self._log_line(line)
                    continue
                self._log_line(_format_log_row(row, line))
                self._handle_row(row)
        finally:
            self._on_exit()

    def _handle_row(self, row: dict[str, Any]) -> None:
        # Track session identity from state-like payloads/events when present.
        self._maybe_capture_session(row)
        msg_type = str(row.get("type") or "")
        if msg_type == "response":
            req_id = str(row.get("id") or "")
            pending = None
            with self._lock:
                if req_id and req_id in self._pending:
                    pending = self._pending.pop(req_id)
            if pending is not None:
                pending.future.set(row)
            else:
                # Unmatched response (e.g. no id) - still emit as event for observers.
                self._emit_event(row)
            return
        # Extension UI requests would block the agent; we cannot answer them
        # interactively. Record and emit so callers can decide (normally none
        # happen in our curated runs).
        self._emit_event(row)

    def _maybe_capture_session(self, row: dict[str, Any]) -> None:
        session_id = None
        session_file = None
        if str(row.get("type") or "") == "response" and row.get("success") is True:
            data = row.get("data")
            if isinstance(data, dict) and row.get("command") == "get_state":
                session_id = data.get("sessionId")
                session_file = data.get("sessionFile")
        # Some events may carry session info; be tolerant.
        data = row.get("data")
        if isinstance(data, dict):
            session_id = session_id or data.get("sessionId") or data.get("session_id")
            session_file = session_file or data.get("sessionFile") or data.get("session_file")
        with self._lock:
            if session_id and not self.session_id:
                self.session_id = str(session_id)
            if session_file and not self.session_file:
                self.session_file = str(session_file)
            if not _is_error_retry_event(row):
                self._last_activity = time.time()

    def _on_exit(self) -> None:
        err = PiRpcProcessExited(self._exit_message())
        pending: list[_Pending]
        with self._lock:
            if self._closed:
                return
            self._closed = True
            pending = list(self._pending.values())
            self._pending.clear()
        for item in pending:
            item.future.set_error(err)

    def _exit_message(self) -> str:
        code = self.proc.poll()
        stderr = self.stderr_text().strip()
        detail = f"pi rpc process exited (code={code})"
        if stderr:
            detail += f": {stderr[-500:]}"
        return detail

    # ---------------------------------------------------------------- commands
    def send_command(self, command: dict[str, Any], *, timeout: float = 30.0) -> dict[str, Any]:
        """Send one command and wait for its response."""
        if not isinstance(command, dict) or not str(command.get("type") or "").strip():
            raise PiRpcError("command must be a dict with a non-empty type")
        if not self.is_alive():
            raise PiRpcProcessExited(self._exit_message())
        payload = dict(command)
        req_id = str(payload.get("id") or "") or f"curator-{uuid.uuid4().hex[:12]}"
        payload["id"] = req_id
        future = FutureResult()
        with self._lock:
            if self._closed:
                raise PiRpcProcessExited(self._exit_message())
            self._pending[req_id] = _Pending(command=str(payload.get("type") or ""), future=future)
        line = _compact_json(payload)
        try:
            stdin = self.proc.stdin
            if stdin is None:
                raise PiRpcError("pi rpc stdin is not available")
            with self._lock:
                # Serialize writes so JSONL lines never interleave.
                stdin.write(line + "\n")
                stdin.flush()
        except Exception as exc:
            with self._lock:
                self._pending.pop(req_id, None)
            if not self.is_alive():
                raise PiRpcProcessExited(self._exit_message()) from exc
            raise PiRpcError(f"failed to write PI RPC command: {exc}") from exc
        try:
            response = future.wait(timeout=timeout)
        except PiRpcTimeout:
            with self._lock:
                self._pending.pop(req_id, None)
            raise
        if response.get("type") == "response" and response.get("success") is False:
            raise PiRpcError(str(response.get("error") or "PI RPC command failed"))
        return response

    def send_fire_and_forget(self, command: dict[str, Any]) -> str:
        """Send one command without waiting for a response (rarely needed)."""
        if not self.is_alive():
            raise PiRpcProcessExited(self._exit_message())
        payload = dict(command)
        req_id = str(payload.get("id") or "") or f"curator-{uuid.uuid4().hex[:12]}"
        payload["id"] = req_id
        line = _compact_json(payload)
        stdin = self.proc.stdin
        if stdin is None:
            raise PiRpcError("pi rpc stdin is not available")
        with self._lock:
            stdin.write(line + "\n")
            stdin.flush()
        return req_id

    # ------------------------------------------------------------- convenience
    def get_state(self, *, timeout: float = 15.0) -> dict[str, Any]:
        resp = self.send_command({"type": "get_state"}, timeout=timeout)
        data = resp.get("data")
        return data if isinstance(data, dict) else {}

    def get_messages(self, *, timeout: float = 30.0) -> list[dict[str, Any]]:
        resp = self.send_command({"type": "get_messages"}, timeout=timeout)
        data = resp.get("data")
        if isinstance(data, dict):
            messages = data.get("messages")
            if isinstance(messages, list):
                return [m for m in messages if isinstance(m, dict)]
        return []

    def prompt(
        self,
        message: str,
        *,
        streaming_behavior: str | None = None,
        timeout: float = 30.0,
    ) -> dict[str, Any]:
        cmd: dict[str, Any] = {"type": "prompt", "message": message}
        if streaming_behavior in {"steer", "followUp"}:
            cmd["streamingBehavior"] = streaming_behavior
        return self.send_command(cmd, timeout=timeout)

    def steer(self, message: str, *, timeout: float = 30.0) -> dict[str, Any]:
        return self.send_command({"type": "steer", "message": message}, timeout=timeout)

    def follow_up(self, message: str, *, timeout: float = 30.0) -> dict[str, Any]:
        return self.send_command({"type": "follow_up", "message": message}, timeout=timeout)

    def abort(self, *, timeout: float = 15.0) -> dict[str, Any]:
        return self.send_command({"type": "abort"}, timeout=timeout)

    def set_model(self, provider: str, model_id: str, *, timeout: float = 30.0) -> dict[str, Any]:
        return self.send_command({"type": "set_model", "provider": provider, "modelId": model_id}, timeout=timeout)

    def compact(self, *, timeout: float = 240.0) -> dict[str, Any]:
        return self.send_command({"type": "compact"}, timeout=timeout)

    def set_thinking_level(self, level: str, *, timeout: float = 15.0) -> dict[str, Any]:
        return self.send_command({"type": "set_thinking_level", "level": level}, timeout=timeout)

    def set_steering_mode(self, mode: str, *, timeout: float = 15.0) -> dict[str, Any]:
        return self.send_command({"type": "set_steering_mode", "mode": mode}, timeout=timeout)

    def set_follow_up_mode(self, mode: str, *, timeout: float = 15.0) -> dict[str, Any]:
        return self.send_command({"type": "set_follow_up_mode", "mode": mode}, timeout=timeout)

    def new_session(self, parent_session: str | None = None, *, timeout: float = 30.0) -> dict[str, Any]:
        cmd: dict[str, Any] = {"type": "new_session"}
        if parent_session:
            cmd["parentSession"] = parent_session
        return self.send_command(cmd, timeout=timeout)

    def switch_session(self, session_path: str, *, timeout: float = 30.0) -> dict[str, Any]:
        return self.send_command({"type": "switch_session", "sessionPath": session_path}, timeout=timeout)

    # ---------------------------------------------------------------- lifecycle
    def close(self, *, grace_s: float = 2.0) -> None:
        """Graceful shutdown: close stdin, wait for natural exit, then terminate."""
        with self._lock:
            if self._closed:
                # still reap
                pass
        try:
            if self.proc.stdin:
                self.proc.stdin.close()
        except Exception:
            pass
        if self.proc.poll() is None:
            # Give the process a chance to exit cleanly after stdin closes.
            with contextlib.suppress(Exception):
                self.proc.wait(timeout=grace_s)
        if self.proc.poll() is None:
            try:
                pgid = os.getpgid(self.proc.pid)
            except Exception:
                pgid = None
            for sig, wait_s in ((signal.SIGTERM, grace_s), (signal.SIGKILL, 1.0)):
                if self.proc.poll() is not None:
                    break
                try:
                    if pgid is not None:
                        os.killpg(pgid, sig)
                    else:
                        self.proc.send_signal(sig)
                except Exception:
                    with contextlib.suppress(Exception):
                        self.proc.terminate()
                try:
                    self.proc.wait(timeout=wait_s)
                    break
                except Exception:
                    continue
        with self._lock:
            if not self._closed:
                self._closed = True
                err = PiRpcProcessExited(self._exit_message())
                pending = list(self._pending.values())
                self._pending.clear()
            else:
                pending = []
        for item in pending:
            item.future.set_error(err)

    def wait(self, timeout: float | None = None) -> int:
        return self.proc.wait(timeout=timeout)


def start_pi_rpc_process(
    command: list[str],
    *,
    cwd: str,
    log_path: str | None = None,
    env: dict[str, str] | None = None,
) -> PiRpcSession:
    """Start a PI RPC process and its reader threads."""
    # Ensure log directory exists.
    if log_path:
        Path(log_path).parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.Popen(
        command,
        cwd=cwd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
        env=env,
        start_new_session=True,
    )
    session = PiRpcSession(command=list(command), cwd=cwd, proc=proc, log_path=log_path)
    session.start_reader()
    return session
