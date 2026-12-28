"""PI CLI transport: the same HarnessClient contract, over PI session files.

PI has no HTTP API and no daemon. For one-shot probe/legacy runs it can use
``pi --print --mode json``; for live sessions (job execution, operator chat,
reminders) it uses ``pi --mode rpc`` (JSONL stdin/stdout, see
curator.pi_rpc). Every session is also persisted as a ``.jsonl`` file under the
agent directory, so file-based reads remain the fallback and the source of
truth for session discovery.

- ``list_sessions`` enumerates the session files and reads each header.
- ``last_message`` / ``recent_messages`` convert PI message entries into the
  OpenCode-shaped message the stall watchdog already understands. When a live
  RPC session exists for the session id, ``recent_messages`` prefers the live
  RPC ``get_messages`` view.
- ``run`` launches a live PI RPC process, sends the initial prompt, and returns
  a RunHandle compatible with the supervisor. The process stays alive (and
  steerable via RPC) until the prompted work completes, then exits.
- ``send_synthetic_message`` delivers steer/follow_up/prompt to a live RPC
  session.
- ``interrupt_session`` aborts a live RPC session when present; otherwise it
  reports whether the session file exists.

Provider prefixes: catalog model IDs carry an Alpaca provider prefix; known
prefixes map to PI provider names, unknown prefixes pass through.
"""

from __future__ import annotations

import contextlib
import json
import os
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from .harness import (
    CommandResult,
    CommandRunner,
    RunHandle,
    canonical,
    session_directory,
    subprocess_runner,
)
from .pi_rpc import PiRpcSession, start_pi_rpc_process

#: The PI binary. Pinned in Dockerfile.curator; overridable for tests.
PI_BIN = os.environ.get("PI_BIN", "pi")

#: Alpaca catalog provider prefix -> PI provider name. PI reads OpenRouter,
#: NVIDIA, OpenCode (Zen), Cloudflare, Hugging Face, Groq, Google, Anthropic,
#: OpenAI, DeepSeek, Cerebras, xAI, Mistral, Together, Fireworks, Baseten,
#: Moonshot, MiniMax, Cohere, and Ollama keys natively. ``orcarouter`` is not a
#: PI built-in: the host's PI models.json defines it as a custom provider, so
#: the prefix passes through unchanged.
PROVIDER_ALIASES = {
    "openrouter": "openrouter",
    "nvidia": "nvidia",
    "nim": "nvidia",
    "opencode": "opencode",
    "opencode_zen": "opencode",
    "huggingface": "huggingface",
    "hf": "huggingface",
    "cloudflare": "cloudflare",
    "groq": "groq",
    "gemini": "google",
    "google": "google",
    "deepseek": "deepseek",
    "claude": "anthropic",
    "anthropic": "anthropic",
    "openai": "openai",
    "codex": "openai",
    "orcarouter": "orcarouter",
    "cohere": "cohere",
    "ollama": "ollama",
    "cerebras": "cerebras",
    "xai": "xai",
    "mistral": "mistral",
    "together": "together",
    "fireworks": "fireworks",
    "baseten": "baseten",
    "moonshot": "moonshot",
    "minimax": "minimax",
}


def split_model(native_id: str) -> tuple[str, str]:
    """Split a catalog native ID into ``(pi_provider, pi_model)``.

    ``openrouter/anthropic/claude-x`` splits at the first slash only: the
    provider is the first segment, the model keeps every remaining slash. An
    ID without a slash names a model PI resolves across its providers, so the
    provider is empty and ``--provider`` is omitted.
    """
    native = str(native_id or "").strip()
    if "/" not in native:
        return "", native
    prefix, _, rest = native.partition("/")
    prefix_norm = prefix.strip().lower()
    if not prefix_norm or not rest:
        return "", native
    return PROVIDER_ALIASES.get(prefix_norm, prefix_norm), rest


def pi_command(binary: str, native_id: str, session_id: str | None = None) -> list[str]:
    """The PI argv options for one model/prompt run, prompt excluded.

    ``--print`` makes PI run once and exit; ``--mode json`` writes the JSONL
    event stream to stdout (diagnostics go to stderr), which is what the
    supervisor captures in the attempt log. ``--session`` resumes an existing
    session; without it PI opens a new one.
    """
    provider, model = split_model(native_id)
    argv = [binary]
    if provider:
        argv += ["--provider", provider]
    argv += ["--model", model, "--print", "--mode", "json"]
    if session_id:
        argv += ["--session", str(session_id)]
    return argv


def pi_rpc_command(binary: str, native_id: str, session_id: str | None = None) -> list[str]:
    """The PI argv for a live RPC session (no prompt; commands go over stdin).

    ``--mode rpc`` speaks JSONL on stdin/stdout. ``--session`` resumes an
    existing session file/id when provided.
    """
    provider, model = split_model(native_id)
    argv = [binary]
    if provider:
        argv += ["--provider", provider]
    argv += ["--model", model, "--mode", "rpc"]
    if session_id:
        argv += ["--session", str(session_id)]
    return argv


def default_agent_dir() -> Path:
    """PI's agent directory: CURATOR_PI_HOME, then PI_CODING_AGENT_DIR, then ~/.pi/agent."""
    override = os.environ.get("CURATOR_PI_HOME", "").strip()
    if override:
        return Path(override).expanduser()
    pi_dir = os.environ.get("PI_CODING_AGENT_DIR", "").strip()
    if pi_dir:
        return Path(pi_dir).expanduser()
    return Path.home() / ".pi" / "agent"


def default_sessions_dir(agent_dir: Path) -> Path:
    """PI's session directory: PI_CODING_AGENT_SESSION_DIR overrides agent_dir/sessions."""
    override = os.environ.get("PI_CODING_AGENT_SESSION_DIR", "").strip()
    if override:
        return Path(override).expanduser()
    return agent_dir / "sessions"


def iso_to_epoch(value: Any) -> float | None:
    """An ISO 8601 timestamp to epoch seconds, or None when absent or malformed."""
    if not value:
        return None
    try:
        return datetime.fromisoformat(str(value).replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None


def read_entries(path: Path) -> list[dict[str, Any]]:
    """Every parsable JSONL entry of a session file, in file order.

    A malformed line is skipped, never fatal: a session file with one corrupt
    line still reports its other entries.
    """
    entries: list[dict[str, Any]] = []
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return entries
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(row, dict):
            entries.append(row)
    return entries


def _first_entry(path: Path) -> dict[str, Any] | None:
    """The first parsable entry of a session file (its header), or None."""
    try:
        with path.open(encoding="utf-8", errors="replace") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(row, dict):
                    return row
    except OSError:
        return None
    return None


def _entry_ms(entry: dict[str, Any]) -> int:
    """An entry's timestamp in epoch milliseconds, 0 when unknown."""
    epoch = iso_to_epoch(entry.get("timestamp"))
    return int(epoch * 1000) if epoch else 0


def _message_of(entry: dict[str, Any]) -> dict[str, Any]:
    message = entry.get("message")
    return message if isinstance(message, dict) else {}


def _tool_result_text(message: dict[str, Any]) -> str:
    """The text of a toolResult message: a string, or its content parts joined."""
    content = message.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            str(item.get("text") or "") for item in content if isinstance(item, dict)
        )
    return ""


def _collect_tool_results(entries: list[dict[str, Any]]) -> dict[str, tuple[str, bool]]:
    """toolCallId -> (output text, is_error) for every toolResult entry."""
    results: dict[str, tuple[str, bool]] = {}
    for entry in entries:
        if entry.get("type") != "message":
            continue
        message = _message_of(entry)
        if message.get("role") != "toolResult":
            continue
        call_id = str(message.get("toolCallId") or "")
        if call_id:
            results[call_id] = (_tool_result_text(message), bool(message.get("isError")))
    return results


def _content_blocks(message: dict[str, Any]) -> list[dict[str, Any]]:
    """A message's content blocks; a bare string is one text block."""
    content = message.get("content")
    if isinstance(content, str):
        return [{"type": "text", "text": content}] if content else []
    if isinstance(content, list):
        return [block for block in content if isinstance(block, dict)]
    return []


def _is_empty_error_entry(entry: dict[str, Any]) -> bool:
    """True when a PI session entry is an empty failed/aborted assistant turn.

    PI's built-in auto-retry appends a fresh empty assistant entry
    (``stopReason: "error"`` or ``"aborted"``, no content blocks) on every
    provider timeout. Treating those entries as progress resets the stall
    watchdog on each 5-minute retry and traps a job on a hanging provider.
    """
    if entry.get("type") != "message":
        return False
    message = _message_of(entry)
    return (
        message.get("role") == "assistant"
        and str(message.get("stopReason") or "") in {"error", "aborted"}
        and not _content_blocks(message)
    )


def _rpc_message_to_entry(message: dict[str, Any], index: int) -> dict[str, Any]:
    """Normalize an RPC get_messages message into the session-entry shape."""
    if "message" in message and isinstance(message.get("message"), dict):
        # Already an entry-like shape.
        entry = dict(message)
        if "type" not in entry:
            entry["type"] = "message"
        return entry
    return {
        "type": "message",
        "id": str(message.get("id") or f"rpc-{index}"),
        "parentId": "",
        "timestamp": message.get("timestamp") or 0,
        "message": message,
    }


def _assistant_message(
    entry: dict[str, Any], message: dict[str, Any], results: dict[str, tuple[str, bool]]
) -> dict[str, Any]:
    """One PI assistant entry as an OpenCode-shaped message the watchdog reads.

    Text and thinking blocks become text/reasoning parts. Each tool call
    becomes a tool part whose status follows its result: running until the
    matching toolResult entry appears, then completed or error. The start time
    is the assistant entry's own timestamp, so the loop detector's ``since``
    filter and the long-tool ceiling both see honest ages.
    """
    started_ms = _entry_ms(entry)
    parts: list[dict[str, Any]] = []
    for block in _content_blocks(message):
        block_type = str(block.get("type") or "")
        if block_type == "text":
            parts.append({"type": "text", "text": str(block.get("text") or "")})
        elif block_type == "thinking":
            text = str(block.get("thinking") or block.get("text") or "")
            parts.append({"type": "reasoning", "reasoning": text})
        elif block_type == "toolCall":
            call_id = str(block.get("id") or block.get("toolCallId") or "")
            name = str(block.get("toolName") or block.get("name") or block.get("tool") or "")
            arguments = block.get("arguments")
            if arguments is None:
                arguments = block.get("input")
            if arguments is None:
                arguments = block.get("args")
            if not isinstance(arguments, dict):
                arguments = {} if arguments is None else {"raw": str(arguments)}
            result = results.get(call_id)
            if result is None:
                status, output = "running", ""
            else:
                output, is_error = result
                status = "error" if is_error else "completed"
            parts.append(
                {
                    "type": "tool",
                    "tool": name,
                    "state": {
                        "status": status,
                        "input": arguments,
                        "output": output,
                        "time": {"start": started_ms},
                    },
                }
            )
        else:
            # An unknown block type still carries progress: keep a bounded
            # digest of it so the fingerprint grows while PI streams it.
            parts.append({"type": "text", "text": json.dumps(block, default=str)[:2000]})
    return {
        "id": str(entry.get("id") or entry.get("parentId") or ""),
        "role": "assistant",
        "parts": parts,
    }


class _PiRpcRunHandle(RunHandle):
    """RunHandle for a live RPC process, with the RPC session attached.

    Pi ends with 0 also when the provider refused the last request. Read as a finished run without work, a
    used-up model counted as a failed check of the job (Dec 2026), so such a run ends with 1 and its reason.
    """

    def __init__(self, rpc: PiRpcSession, log_path: str | None = None) -> None:
        super().__init__(rpc.proc, log_path)
        self.rpc = rpc
        self.refusal = ""
        self._said = False
        rpc.add_event_listener(self._note)

    def _note(self, event: dict[str, Any]) -> None:
        message = event.get("message")
        if event.get("type") == "message_end" and isinstance(message, dict) and message.get("role") == "assistant":
            failed = message.get("stopReason") == "error"
            self.refusal = str(message.get("errorMessage") or "the provider gave no reason") if failed else ""

    def _code(self, code: int | None) -> int | None:
        if code is None:
            return None
        reader = self.rpc._stdout_thread
        if reader is not None and reader is not threading.current_thread():
            reader.join(timeout=2.0)  # the last events may still be on their way
        if not self.refusal:
            return code
        if not self._said:
            self._said = True
            self.rpc._log_line("Error: " + " ".join(self.refusal.split())[:1500])
        return code or 1

    def poll(self) -> int | None:
        return self._code(self.proc.poll())

    def wait(self, timeout: float | None = None) -> int:
        return int(self._code(self.proc.wait(timeout=timeout)) or 0)


class PiClient:
    """The PI CLI transport, as a :class:`~curator.harness.HarnessClient`."""

    def __init__(
        self,
        runner: CommandRunner = subprocess_runner,
        binary: str = PI_BIN,
        agent_dir: str | os.PathLike[str] | None = None,
        sessions_dir: str | os.PathLike[str] | None = None,
    ) -> None:
        self.runner = runner
        self.binary = binary
        self.agent_dir = Path(agent_dir).expanduser() if agent_dir is not None else default_agent_dir()
        self.sessions_dir = (
            Path(sessions_dir).expanduser() if sessions_dir is not None else default_sessions_dir(self.agent_dir)
        )
        self._rpc_lock = threading.Lock()
        self._rpc_sessions: dict[str, PiRpcSession] = {}  # session_id -> live rpc
        self._rpc_by_file: dict[str, PiRpcSession] = {}    # session file path -> live rpc
        self._rpc_unbound: list[PiRpcSession] = []          # started but session id unknown yet

    def _locked_in(self, argv: list[str]) -> tuple[list[str], dict[str, str]]:
        """The command and environment that keep all of Pi in the job's folder.

        OpenCode refuses writes outside it by a rule and gives the commands a confined shell. Pi has neither,
        so the whole program starts in the same lock (Landlock): its commands and its own write tool alike.
        """
        env = {key: value for key, value in os.environ.items() if key != "CURATOR_TOKEN"}
        if sys.platform != "linux":
            return argv, env
        self.sessions_dir.mkdir(parents=True, exist_ok=True)
        env["CURATOR_PI_SESSIONS"] = str(self.sessions_dir)
        lock = str(Path(__file__).resolve().with_name("confine.py"))
        return [sys.executable, "-I", lock, "-c", 'exec "$0" "$@"', *argv], env

    # ------------------------------------------------------------- live rpc
    def _register_rpc(self, rpc: PiRpcSession) -> None:
        with self._rpc_lock:
            if rpc.session_id:
                self._rpc_sessions[rpc.session_id] = rpc
            if rpc.session_file:
                self._rpc_by_file[str(Path(rpc.session_file))] = rpc
            if not rpc.session_id and not rpc.session_file and rpc not in self._rpc_unbound:
                self._rpc_unbound.append(rpc)

    def _bind_rpc(self, rpc: PiRpcSession, *, session_id: str | None = None, session_file: str | None = None) -> None:
        with self._rpc_lock:
            if session_id:
                rpc.session_id = str(session_id)
                self._rpc_sessions[rpc.session_id] = rpc
            if session_file:
                rpc.session_file = str(session_file)
                self._rpc_by_file[str(Path(session_file))] = rpc
            if rpc.session_id or rpc.session_file:
                self._rpc_unbound = [item for item in self._rpc_unbound if item is not rpc]

    def _forget_rpc(self, rpc: PiRpcSession) -> None:
        with self._rpc_lock:
            if rpc.session_id:
                self._rpc_sessions.pop(rpc.session_id, None)
            if rpc.session_file:
                self._rpc_by_file.pop(str(Path(rpc.session_file)), None)
            self._rpc_unbound = [item for item in self._rpc_unbound if item is not rpc]

    def live_rpc_for_session(self, session_id: str) -> PiRpcSession | None:
        target = str(session_id or "").strip()
        if not target:
            return None
        with self._rpc_lock:
            rpc = self._rpc_sessions.get(target)
            if rpc is not None and rpc.is_alive():
                return rpc
            # A session file may be known; try to match by file name containing id.
            for candidate in list(self._rpc_unbound):
                if candidate.is_alive():
                    continue
                self._rpc_unbound = [item for item in self._rpc_unbound if item is not candidate]
        # Fall back: look up by session file path.
        path = self.find_session_file(target)
        if path is not None:
            with self._rpc_lock:
                rpc = self._rpc_by_file.get(str(path))
                if rpc is not None and rpc.is_alive():
                    return rpc
        return None

    def any_live_rpc(self) -> list[PiRpcSession]:
        with self._rpc_lock:
            items = list(self._rpc_sessions.values()) + list(self._rpc_unbound)
        seen: set[int] = set()
        out: list[PiRpcSession] = []
        for item in items:
            ident = id(item)
            if ident in seen:
                continue
            seen.add(ident)
            if item.is_alive():
                out.append(item)
        return out

    def close(self) -> None:
        """Close all live RPC processes (service shutdown)."""
        for rpc in self.any_live_rpc():
            with contextlib.suppress(Exception):
                rpc.close()
            self._forget_rpc(rpc)

    # ------------------------------------------------------------- session io
    def find_session_file(self, session_id: str) -> Path | None:
        """The session file of one session ID, wherever under the sessions root."""
        target = str(session_id or "").strip()
        if not target or not self.sessions_dir.is_dir():
            return None
        paths = sorted(self.sessions_dir.glob("*/*.jsonl")) + sorted(self.sessions_dir.glob("*.jsonl"))
        for path in paths:
            header = _first_entry(path)
            if header is not None and str(header.get("id") or "") == target:
                return path
        return None

    def _session_raw(self, path: Path, header: dict[str, Any]) -> dict[str, Any]:
        """The raw session dict shape the shared helpers read (location, time)."""
        created = iso_to_epoch(header.get("timestamp") or header.get("time"))
        try:
            updated_ms = int(path.stat().st_mtime * 1000)
        except OSError:
            updated_ms = 0
        cwd = str(header.get("cwd") or header.get("directory") or header.get("workingDirectory") or "")
        session_id = str(header.get("id") or header.get("sessionId") or "")
        # Keep both shapes: shared helpers read location.directory/time.updated,
        # and some callers/tests may provide or expect the flat fields.
        return {
            "id": session_id,
            "sessionID": session_id,
            "location": {"directory": cwd},
            "directory": cwd,
            "time": {
                "created": int(created * 1000) if created else updated_ms,
                "updated": updated_ms or (int(created * 1000) if created else 0),
            },
            "file": str(path),
        }

    def list_sessions(self, *, cwd: str) -> list[dict[str, Any]]:
        """Every PI session file, as raw dicts; ``cwd`` is ignored like the
        OpenCode client's (callers filter by canonical directory)."""
        rows: list[dict[str, Any]] = []
        if not self.sessions_dir.is_dir():
            return rows
        paths = sorted(self.sessions_dir.glob("*/*.jsonl")) + sorted(self.sessions_dir.glob("*.jsonl"))
        for path in paths:
            header = _first_entry(path)
            if header is None:
                continue
            if not str(header.get("id") or ""):
                continue
            rows.append(self._session_raw(path, header))
        return rows

    def session_detail(self, session_id: str, *, cwd: str) -> dict[str, Any] | None:
        path = self.find_session_file(session_id)
        if path is None:
            return None
        header = _first_entry(path)
        if header is None:
            return None
        raw = self._session_raw(path, header)
        entries = read_entries(path)
        inp = out = reasoning = cache_read = cache_write = 0
        saw_usage = False
        for entry in entries:
            if entry.get("type") != "message":
                continue
            message = _message_of(entry)
            if message.get("role") != "assistant":
                continue
            usage = message.get("usage")
            if not isinstance(usage, dict):
                continue
            saw_usage = True

            def _int(value: Any) -> int:
                try:
                    if value is None or isinstance(value, bool):
                        return 0
                    return int(value)
                except (TypeError, ValueError):
                    return 0

            inp += _int(usage.get("input"))
            out += _int(usage.get("output"))
            reasoning += _int(usage.get("reasoning"))
            cache_read += _int(usage.get("cacheRead"))
            cache_write += _int(usage.get("cacheWrite"))
        if saw_usage:
            raw["tokens"] = {
                "input": inp,
                "output": out,
                "reasoning": reasoning,
                "cache": {"read": cache_read, "write": cache_write},
            }
        return raw

    def last_message(self, session_id: str, *, cwd: str) -> dict[str, Any] | None:
        """The newest activity of a session, in the watchdog's message shape.

        The walk runs from the end of the file: toolResult entries that answer
        the newest assistant message are collected first, then the assistant
        message itself is converted. A session with no assistant message yet
        reports its newest message entry, so an early poll is not empty.
        """
        path = self.find_session_file(session_id)
        if path is None:
            return None
        entries = read_entries(path)
        results: dict[str, tuple[str, bool]] = {}
        for entry in reversed(entries):
            if entry.get("type") != "message" or _is_empty_error_entry(entry):
                continue
            message = _message_of(entry)
            role = message.get("role")
            if role == "toolResult":
                call_id = str(message.get("toolCallId") or "")
                if call_id:
                    results[call_id] = (_tool_result_text(message), bool(message.get("isError")))
                continue
            if role == "assistant":
                return _assistant_message(entry, message, results)
        for entry in reversed(entries):
            if entry.get("type") == "message" and not _is_empty_error_entry(entry):
                message = _message_of(entry)
                role = str(message.get("role") or "")
                text = ""
                if role != "toolResult":
                    text = _tool_result_text(message) if isinstance(message.get("content"), str) else "".join(
                        str(block.get("text") or "")
                        for block in _content_blocks(message)
                        if block.get("type") == "text"
                    )
                return {"id": str(entry.get("id") or ""), "role": role, "parts": [{"type": "text", "text": text}]}
        return None

    def recent_messages(self, session_id: str, *, cwd: str, limit: int = 40) -> list[dict[str, Any]]:
        """The newest assistant messages, converted for loop detection.

        Prefers live RPC get_messages when a live session exists (so operator
        chat sees the current in-memory state), falls back to session file.
        """
        rpc = self.live_rpc_for_session(session_id)
        if rpc is not None:
            try:
                raw = rpc.get_messages(timeout=15.0)
                entries = [_rpc_message_to_entry(msg, i) for i, msg in enumerate(raw)]
                results = _collect_tool_results(entries)
                messages: list[dict[str, Any]] = []
                for entry in entries:
                    if entry.get("type") != "message":
                        continue
                    message = _message_of(entry)
                    role = str(message.get("role") or "")
                    if role == "assistant":
                        messages.append(_assistant_message(entry, message, results))
                    elif role in {"user", "toolResult"}:
                        # Preserve non-assistant turns for chat history.
                        text = ""
                        if role == "toolResult":
                            text = _tool_result_text(message)
                        else:
                            blocks = _content_blocks(message)
                            text = "".join(str(b.get("text") or "") for b in blocks if b.get("type") == "text")
                        parts = [{"type": "text", "text": text}] if text else []
                        if role == "toolResult":
                            parts = [{"type": "tool", "tool": str(message.get("toolName") or message.get("tool") or ""), "state": {"status": "error" if message.get("isError") else "completed", "input": {}, "output": text, "time": {"start": 0}}}]
                        messages.append({"id": str(entry.get("id") or f"rpc-{role}"), "role": role, "parts": parts})
                if limit and limit > 0:
                    messages = messages[-limit:]
                return messages
            except Exception:
                pass
        path = self.find_session_file(session_id)
        if path is None:
            return []
        entries = read_entries(path)
        results = _collect_tool_results(entries)
        messages: list[dict[str, Any]] = []
        for entry in entries:
            if entry.get("type") != "message":
                continue
            message = _message_of(entry)
            if message.get("role") != "assistant":
                continue
            messages.append(_assistant_message(entry, message, results))
        if limit and limit > 0:
            messages = messages[-limit:]
        return messages

    def all_messages(self, session_id: str, *, cwd: str) -> list[dict[str, Any]]:
        """The whole session, oldest first, with the user's turns and compaction summaries."""
        path = self.find_session_file(session_id)
        if path is None:
            return []
        entries = read_entries(path)
        results = _collect_tool_results(entries)
        rows: list[dict[str, Any]] = []
        for entry in entries:
            if entry.get("type") == "compaction":
                rows.append({"role": "compaction", "summary": str(entry.get("summary") or "")})
            if entry.get("type") != "message":
                continue
            message = _message_of(entry)
            if message.get("role") == "assistant":
                rows.append({**_assistant_message(entry, message, results), "role": "assistant"})
            elif message.get("role") == "user":
                content = message.get("content")
                text = content if isinstance(content, str) else "".join(
                    str(block.get("text") or "") for block in _content_blocks(message) if block.get("type") == "text"
                )
                rows.append({"role": "user", "parts": [{"type": "text", "text": text}]})
        return rows

    def session_tokens(self, session_id: str, *, cwd: str) -> int | None:
        """Tokens in the session's live context: what the newest answer read and wrote.

        None when unknown, which includes the time between a compaction and the
        first answer after it.
        """
        path = self.find_session_file(session_id)
        for entry in reversed(read_entries(path) if path is not None else []):
            if entry.get("type") == "compaction":
                return None
            message = _message_of(entry) if entry.get("type") == "message" else {}
            usage = message.get("usage") if message.get("role") == "assistant" else None
            if isinstance(usage, dict):
                try:
                    total = sum(int(usage.get(key) or 0) for key in ("input", "output", "cacheRead", "cacheWrite"))
                except (TypeError, ValueError):
                    return None
                if total:
                    return total
        return None

    def compacted_copy(self, session_id: str, model: str, *, cwd: str, timeout: float = 240.0) -> str:
        """A copy of the session, compacted by ``model``. "" when that did not work.

        The original file is not touched, like :meth:`OpenCodeClient.compacted_copy`.
        """
        path = self.find_session_file(session_id)
        if path is None:
            return ""
        copy_id = ""
        compacted = False
        argv, env = self._locked_in([*pi_rpc_command(self.binary, model), "--fork", str(path)])
        rpc = start_pi_rpc_process(argv, cwd=cwd, env=env)
        try:
            copy_id = str(rpc.get_state(timeout=30.0).get("sessionId") or "")
            if copy_id and copy_id != session_id:
                rpc.compact(timeout=timeout)
                compacted = True
        except Exception:  # the full session is still there
            compacted = False
        finally:
            rpc.close()
        if copy_id and copy_id != session_id and not compacted:
            self.delete_session(copy_id, cwd=cwd)
        return copy_id if compacted else ""

    def running_background_shells(self, session_id: str, *, cwd: str) -> list[dict[str, Any]]:
        """PI runs tools in the foreground of its own process: no background jobs."""
        return []

    def last_activity(self, session_id: str) -> float | None:
        """When the session file last showed real progress.

        Usually the newer of the header timestamp and the file mtime. When the
        newest entry on disk is an empty failed/aborted assistant turn (such as
        PI's 5-minute provider timeout retries), the file mtime only reflects
        the retry error, so we report the timestamp of the newest non-error
        entry instead.
        """
        path = self.find_session_file(session_id)
        if path is None:
            return None
        entries = read_entries(path)
        header = entries[0] if entries else _first_entry(path)
        best: float | None = iso_to_epoch(header.get("timestamp")) if header is not None else None
        if entries and _is_empty_error_entry(entries[-1]):
            for entry in reversed(entries):
                if _is_empty_error_entry(entry):
                    continue
                stamp = iso_to_epoch(entry.get("timestamp"))
                if not stamp:
                    ms = _entry_ms(entry)
                    stamp = (ms / 1000.0) if ms else None
                if stamp and (best is None or stamp > best):
                    best = stamp
                if entry.get("type") == "message":
                    break
            return best
        try:
            mtime = path.stat().st_mtime
        except OSError:
            mtime = 0.0
        if best is None or mtime > best:
            best = mtime if mtime else best
        return best

    def interrupt_session(self, session_id: str, *, cwd: str) -> bool:
        """Interrupt a live RPC session when present, else report file existence.

        For a live RPC session this sends ``abort`` (and is treated as success if
        the command is accepted). For a file-only session the file's existence
        means there is no live writer to stop (the caller terminates the run
        handle's process group).
        """
        rpc = self.live_rpc_for_session(session_id)
        if rpc is not None:
            try:
                rpc.abort(timeout=10.0)
                return True
            except Exception:
                # Fall back to file existence; the caller may terminate process.
                pass
        return self.find_session_file(session_id) is not None

    def delete_session(self, session_id: str, *, cwd: str) -> bool:
        """Delete a session by removing its file, as PI itself does."""
        path = self.find_session_file(session_id)
        if path is None:
            return False
        try:
            path.unlink()
        except OSError:
            return False
        return True

    # ------------------------------------------------------------------ api io
    def api_get(self, path: str, *, cwd: str) -> Any:
        raise RuntimeError("PI has no HTTP API; the curator reads PI session files on disk")

    def api_post(self, path: str, *, cwd: str) -> Any:
        raise RuntimeError("PI has no HTTP API; the curator reads PI session files on disk")

    # ------------------------------------------------------------------- runs
    def probe(
        self, model: str, prompt: str, *, cwd: str, timeout: float, session_id: str | None = None
    ) -> CommandResult:
        argv, env = self._locked_in([*pi_command(self.binary, model, session_id), prompt])
        return self.runner(argv, cwd=cwd, stdin_text="", timeout=timeout, env=env)

    def run(
        self, model: str, prompt: str, *, cwd: str, log_path: str | None = None, session_id: str | None = None
    ) -> RunHandle:
        """Run a prompt as a live PI RPC session.

        Starts ``pi --mode rpc``, sends the initial prompt, and returns a
        RunHandle. The process stays alive (steerable) while the prompt runs and
        exits once the agent becomes idle after completion, so the supervisor can
        wait() on it as before. The live RPC session is registered for notifier
        delivery.
        """
        argv, env = self._locked_in(pi_rpc_command(self.binary, model, session_id=session_id))
        rpc = start_pi_rpc_process(argv, cwd=cwd, log_path=log_path, env=env)
        handle = _PiRpcRunHandle(rpc, log_path)
        # If resuming a known session, bind immediately.
        if session_id:
            self._bind_rpc(rpc, session_id=str(session_id))
            # Also try to bind the session file path.
            path = self.find_session_file(str(session_id))
            if path is not None:
                self._bind_rpc(rpc, session_file=str(path))
        else:
            self._register_rpc(rpc)

        def _on_event(_event: dict[str, Any]) -> None:
            # Opportunistically bind session identity from get_state responses.
            if rpc.session_id or rpc.session_file:
                self._bind_rpc(rpc, session_id=rpc.session_id, session_file=rpc.session_file)

        rpc.add_event_listener(_on_event)

        # Discover session identity early (best effort).
        def _bootstrap() -> None:
            try:
                state = rpc.get_state(timeout=15.0)
                sid = str(state.get("sessionId") or "").strip()
                sfile = str(state.get("sessionFile") or "").strip()
                if sid or sfile:
                    self._bind_rpc(rpc, session_id=sid or None, session_file=sfile or None)
            except Exception:
                pass
            # Send the initial prompt.
            try:
                rpc.prompt(prompt, timeout=30.0)
            except Exception as exc:
                # If prompt fails, close so supervisor does not hang.
                handle.refusal = str(exc) or "the prompt was not accepted"
                with contextlib.suppress(Exception):
                    rpc.close()
                return
            # Watch for completion: when agent becomes idle after prompt, exit.
            self._watch_run_completion(rpc)

        threading.Thread(target=_bootstrap, name="pi-rpc-bootstrap", daemon=True).start()
        return handle

    def _watch_run_completion(self, rpc: PiRpcSession) -> None:
        """Close the RPC process once the prompted work is idle/complete.

        Keeps the process alive while running (so notifier can steer) but makes
        run() compatible with supervisor wait() by exiting when done.
        """
        saw_streaming = False
        idle_polls = 0
        deadline = time.time() + 24 * 3600  # safety bound; supervisor has its own limits
        while time.time() < deadline and rpc.is_alive():
            try:
                state = rpc.get_state(timeout=10.0)
                streaming = bool(state.get("isStreaming"))
                pending = int(state.get("pendingMessageCount") or 0)
                sid = str(state.get("sessionId") or "").strip()
                sfile = str(state.get("sessionFile") or "").strip()
                if sid or sfile:
                    self._bind_rpc(rpc, session_id=sid or None, session_file=sfile or None)
                if streaming:
                    saw_streaming = True
                    idle_polls = 0
                elif pending == 0:
                    idle_polls += 1
                else:
                    idle_polls = 0

                # Completion: was streaming, now idle.
                if saw_streaming and not streaming and pending == 0:
                    time.sleep(0.2)  # let final events flush
                    break
                # Quick completion: never observed streaming but has been idle
                # for several polls after prompt was sent.
                if (not saw_streaming) and (not streaming) and pending == 0 and idle_polls >= 3:
                    break
            except Exception:
                if not rpc.is_alive():
                    break
            time.sleep(1.0)
        with contextlib.suppress(Exception):
            rpc.close()
        self._forget_rpc(rpc)

    def send_synthetic_message(
        self,
        session_id: str,
        *,
        cwd: str,
        text: str,
        message_id: str,
        description: str = "Curator reminder",
        metadata: dict[str, Any] | None = None,
        delivery: str = "queue",
        resume: bool = True,
    ) -> Any:
        """Deliver a message to a live PI RPC session.

        Maps curator delivery semantics to PI RPC:
        - ``steer`` -> RPC ``steer`` (interrupts current turn)
        - ``queue``/``follow_up`` -> RPC ``follow_up`` (runs after current turn)
        - when idle, either is delivered as ``follow_up``/``prompt`` safely.

        Returns the RPC response dict. Raises when no live session exists or the
        RPC command fails.
        """
        if not str(session_id or "").strip():
            raise ValueError("a session id is required to send a synthetic message")
        rpc = self.live_rpc_for_session(str(session_id))
        if rpc is None:
            raise RuntimeError(f"no live PI RPC session for {session_id!r}")
        state: dict[str, Any] = {}
        try:
            state = rpc.get_state(timeout=10.0)
        except Exception:
            state = {}
        streaming = bool(state.get("isStreaming"))
        mode = str(delivery or "queue")
        if mode == "follow_up":
            mode = "queue"
        # Prefer explicit RPC commands.
        if mode == "steer":
            if streaming:
                return rpc.steer(text, timeout=30.0)
            # Idle: follow_up queues it; prompt would also work. follow_up is safe.
            return rpc.follow_up(text, timeout=30.0)
        # queue/follow_up semantics
        if streaming:
            return rpc.follow_up(text, timeout=30.0)
        # Idle: send as follow_up (queued) so it runs next; RPC will process it.
        return rpc.follow_up(text, timeout=30.0)

    def sessions_in_worktree(self, worktree: str, *, cwd: str | None = None) -> list[dict[str, Any]]:
        sessions = self.list_sessions(cwd=cwd or worktree)
        return [row for row in sessions if session_directory(row) == canonical(worktree)]


__all__ = [
    "PI_BIN",
    "PROVIDER_ALIASES",
    "PiClient",
    "default_agent_dir",
    "default_sessions_dir",
    "iso_to_epoch",
    "pi_command",
    "read_entries",
    "split_model",
]
