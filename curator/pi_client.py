"""PI CLI transport: the same HarnessClient contract, over PI session files.

PI has no HTTP API and no daemon: ``pi --print --mode json`` runs one prompt
and writes JSONL events to stdout, and every session is a ``.jsonl`` file under
the agent directory (``~/.pi/agent/sessions/<group>/<timestamp>_<id>.jsonl`` by
default). This client therefore reads session state from disk instead of
querying a server:

- ``list_sessions`` enumerates the session files and reads each header (id,
  creation cwd, timestamp), synthesizing the raw dict shape the shared helpers
  expect (``location.directory``, ``time.updated`` in milliseconds).
- ``last_message`` / ``recent_messages`` convert PI message entries into the
  OpenCode-shaped message the stall watchdog already understands: text,
  thinking, and tool-call parts with ``state.status``, ``state.input``,
  ``state.output``, and ``state.time.start``. A tool call with no matching
  ``toolResult`` entry is still running, so the long-tool exemption works.
- ``run`` launches ``pi --provider ... --model ... --print --mode json`` with
  the prompt as the trailing positional argument and streams stdout to the
  attempt log; ``--session <id>`` resumes an existing session.
- ``interrupt_session`` reports whether the session file exists: a PI session
  with no live writer is already quiesced, and the caller stops the client
  process itself through the run handle.

Provider prefixes: catalog model IDs carry an Alpaca provider prefix (for
example ``openrouter/...``, ``nvidia/...``, ``orcarouter/...``). PI takes the
provider and the model separately (``--provider`` / ``--model``); known
Alpaca prefixes are mapped to PI provider names, and an unknown prefix is
passed through so a provider the host configured for PI still resolves.
"""

from __future__ import annotations

import contextlib
import json
import os
import subprocess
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
        created = iso_to_epoch(header.get("timestamp"))
        try:
            updated_ms = int(path.stat().st_mtime * 1000)
        except OSError:
            updated_ms = 0
        return {
            "id": str(header.get("id") or ""),
            "location": {"directory": str(header.get("cwd") or "")},
            "time": {
                "created": int(created * 1000) if created else 0,
                "updated": updated_ms,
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
            if entry.get("type") != "message":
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
            if entry.get("type") == "message":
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
        """The newest assistant messages, converted for loop detection."""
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

    def running_background_shells(self, session_id: str, *, cwd: str) -> list[dict[str, Any]]:
        """PI runs tools in the foreground of its own process: no background jobs."""
        return []

    def last_activity(self, session_id: str) -> float | None:
        """When the session file last changed: the header timestamp or the file
        mtime, whichever is newer. PI appends an entry when a message
        completes, so this is the honest disk-level activity signal; deltas
        inside one long message are not persisted until it ends."""
        path = self.find_session_file(session_id)
        if path is None:
            return None
        best: float | None = None
        header = _first_entry(path)
        if header is not None:
            best = iso_to_epoch(header.get("timestamp"))
        try:
            mtime = path.stat().st_mtime
        except OSError:
            mtime = 0.0
        if best is None or mtime > best:
            best = mtime if mtime else best
        return best

    def interrupt_session(self, session_id: str, *, cwd: str) -> bool:
        """True when the session file exists, live or dead.

        A PI session is a file plus the client process that may be writing it.
        With no live writer the session is already quiesced, and the live case
        is stopped by the caller through the run handle's process-group
        terminate. Reporting the file's existence is what makes the pre-flight
        exclusions work: an old session of this worktree is a stopped session,
        not a writer.
        """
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
    def probe(self, model: str, prompt: str, *, cwd: str, timeout: float) -> CommandResult:
        return self.runner(
            [*pi_command(self.binary, model), prompt],
            cwd=cwd,
            stdin_text="",
            timeout=timeout,
        )

    def run(
        self, model: str, prompt: str, *, cwd: str, log_path: str | None = None, session_id: str | None = None
    ) -> RunHandle:
        argv = [*pi_command(self.binary, model, session_id=session_id), prompt]
        with open(log_path, "ab") if log_path else contextlib.nullcontext(subprocess.DEVNULL) as handle:
            proc = subprocess.Popen(
                argv,
                cwd=cwd,
                stdin=subprocess.DEVNULL,
                stdout=handle,
                stderr=subprocess.STDOUT,
                text=True,
                start_new_session=True,
            )
        return RunHandle(proc, log_path)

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
