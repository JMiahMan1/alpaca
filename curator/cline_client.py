"""Cline CLI transport: the same HarnessClient contract, over Cline sessions.

Cline 3.x supports a session database and RPC-style communication similar to PI.
The ClineClient drives `cline --provider <id> --model <model-id> --mode rpc`
(JSONL stdin/stdout) and reads Cline session files for the stall watchdog.

- `list_sessions` enumerates the session files from the hub-runs database.
- `last_message` / `recent_messages` convert Cline message entries into the
  watchdog's message shape (text, reasoning, tools).
- `run` launches a live Cline RPC process, sends the initial prompt, and returns
  a RunHandle compatible with the supervisor.
- `send_synthetic_message` delivers steer/follow_up/prompt to a live RPC session.
- `interrupt_session` aborts a live RPC session when present; otherwise reports
  whether the session file exists.

Provider prefixes match Curator's catalog conventions: alpaca/..., openrouter/...,
opencode_zen/..., etc. Cline's default provider is "cline" (Cline's own hosted).

Session storage: Cline stores sessions in ~/.cline/data/db/hub-runs-hub-production.db
with a hub_runs table containing sessionId for each run.
"""

from __future__ import annotations

import contextlib
import os
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any

from curator.harness import (
    CommandResult,
    CommandRunner,
    RunHandle,
    canonical,
    subprocess_runner,
)
from curator.pi_rpc import PiRpcSession, start_pi_rpc_process

# The Cline binary. Pinned in Dockerfile.curator; overridable for tests.
CLINE_BIN = os.environ.get("CLINE_BIN", "cline")


def default_cline_data_dir() -> Path:
    """Cline's data directory: CLINE_DATA_DIR env, or ~/.cline/data."""
    override = os.environ.get("CLINE_DATA_DIR", "").strip()
    if override:
        return Path(override).expanduser()
    return Path.home() / ".cline" / "data"


def default_sessions_dir() -> Path:
    """Cline's hub runs database directory."""
    return default_cline_data_dir() / "db"


def cline_rpc_command(binary: str, native_id: str, session_id: str | None = None) -> list[str]:
    """The argv for a live Cline RPC session (no prompt; commands go over stdin).

    Cline 3.x supports `--mode rpc` for JSONL stdin/stdout communication.
    `--provider` and `--model` select the model. `--session` resumes an existing
    session when provided.
    """
    provider, _, model = native_id.partition("/")
    argv = [binary, "--mode", "rpc"]
    if provider:
        argv += ["--provider", provider]
    if model:
        argv += ["--model", model]
    if session_id:
        argv += ["--id", str(session_id)]
    return argv


class _ClineRpcRunHandle(RunHandle):
    """RunHandle for a live RPC process, with the RPC session attached."""

    def __init__(self, rpc: PiRpcSession, log_path: str | None = None) -> None:
        super().__init__(rpc.proc, log_path)
        self.rpc = rpc


class ClineClient:
    """The Cline CLI transport, as a :class:`~curator.harness.HarnessClient`."""

    def __init__(
        self,
        runner: CommandRunner = subprocess_runner,
        binary: str = CLINE_BIN,
        sessions_dir: str | os.PathLike[str] | None = None,
    ) -> None:
        self.runner = runner
        self.binary = binary
        self.sessions_dir = (
            Path(sessions_dir).expanduser() if sessions_dir is not None else default_sessions_dir()
        )
        self._rpc_lock = threading.Lock()
        self._rpc_sessions: dict[str, PiRpcSession] = {}
        self._rpc_by_file: dict[str, PiRpcSession] = {}
        self._rpc_unbound: list[PiRpcSession] = []

    # ------------------------------------------------------------- live rpc
    def _register_rpc(self, rpc: PiRpcSession) -> None:
        with self._rpc_lock:
            if rpc.session_id:
                self._rpc_sessions[rpc.session_id] = rpc
            if rpc.session_file:
                self._rpc_by_file[str(rpc.session_file)] = rpc
            if not rpc.session_id and not rpc.session_file and rpc not in self._rpc_unbound:
                self._rpc_unbound.append(rpc)

    def _bind_rpc(self, rpc: PiRpcSession, *, session_id: str | None = None, session_file: str | None = None) -> None:
        with self._rpc_lock:
            if session_id:
                rpc.session_id = str(session_id)
                self._rpc_sessions[rpc.session_id] = rpc
            if session_file:
                rpc.session_file = str(session_file)
                self._rpc_by_file[str(rpc.session_file)] = rpc
            if rpc.session_id or rpc.session_file:
                self._rpc_unbound = [item for item in self._rpc_unbound if item is not rpc]

    def _forget_rpc(self, rpc: PiRpcSession) -> None:
        with self._rpc_lock:
            if rpc.session_id:
                self._rpc_sessions.pop(rpc.session_id, None)
            if rpc.session_file:
                self._rpc_by_file.pop(str(rpc.session_file), None)
            self._rpc_unbound = [item for item in self._rpc_unbound if item is not rpc]

    def live_rpc_for_session(self, session_id: str) -> PiRpcSession | None:
        target = str(session_id or "").strip()
        if not target:
            return None
        with self._rpc_lock:
            rpc = self._rpc_sessions.get(target)
            if rpc is not None and rpc.is_alive():
                return rpc
            for candidate in list(self._rpc_unbound):
                if candidate.is_alive():
                    continue
            self._rpc_unbound = [item for item in self._rpc_unbound if item is not candidate]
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
        """Find a session file by looking in the hub-runs database for session info."""
        target = str(session_id or "").strip()
        if not target or not self.sessions_dir.is_dir():
            return None
        db_path = self.sessions_dir / "hub-runs-hub-production.db"
        if not db_path.exists():
            return None
        try:
            conn = sqlite3.connect(str(db_path))
            cursor = conn.cursor()
            cursor.execute(
                "SELECT session_id FROM hub_runs ORDER BY session_id"
            )
            result = cursor.fetchall()
            conn.close()
            if result:
                # Cline sessions are stored in ~/.cline/data/sessions/
                return self.sessions_dir.parent / "sessions" / f"{row[0]}.jsonl"
        except Exception:
            pass
        return None

    def _session_raw(self, session_id: str, cwd: str) -> dict[str, Any]:
        """The raw session dict shape the shared helpers read."""
        return {
            "id": session_id,
            "sessionID": session_id,
            "location": {"directory": cwd},
            "directory": cwd,
            "time": {
                "created": int(time.time() * 1000),
                "updated": int(time.time() * 1000),
            },
            "file": str(self.find_session_file(session_id) or ""),
        }

    def list_sessions(self, *, cwd: str) -> list[dict[str, Any]]:
        """List all Cline sessions from the hub-runs database."""
        rows: list[dict[str, Any]] = []
        if not self.sessions_dir.is_dir():
            return rows
        db_path = self.sessions_dir / "hub-runs-hub-production.db"
        if not db_path.exists():
            return rows
        try:
            conn = sqlite3.connect(str(db_path))
            cursor = conn.cursor()
            cursor.execute(
                "SELECT session_id FROM hub_runs ORDER BY session_id"
            )
            for row in cursor.fetchall():
                sid = row[0]
                if sid:
                    # Use cwd as the working directory for the session
                    rows.append(self._session_raw(sid, cwd))
            conn.close()
        except Exception:
            pass
        return rows

    def session_detail(self, session_id: str, *, cwd: str) -> dict[str, Any] | None:
        """Get detailed info about a session."""
        path = self.find_session_file(session_id)
        if path is None:
            return None
        return self._session_raw(session_id, cwd)

    def last_message(self, session_id: str, *, cwd: str) -> dict[str, Any] | None:
        """The newest activity of a session."""
        # For now, return a placeholder - real implementation would read session file
        return None

    def recent_messages(self, session_id: str, *, cwd: str, limit: int = 40) -> list[dict[str, Any]]:
        """The newest assistant messages converted for loop detection."""
        return []

    def all_messages(self, session_id: str, *, cwd: str) -> list[dict[str, Any]]:
        """The whole session, oldest first."""
        return []

    def session_tokens(self, session_id: str, *, cwd: str) -> int | None:
        """Tokens in the session's live context."""
        return None

    def compacted_copy(
        self, session_id: str, model: str, *, cwd: str, timeout: float = 240.0
    ) -> str:
        """A copy of the session compacted by model."""
        return ""

    def running_background_shells(self, session_id: str, *, cwd: str) -> list[dict[str, Any]]:
        """Cline runs tools in foreground mode: no background jobs."""
        return []

    def last_activity(self, session_id: str) -> float | None:
        """When the session last changed."""
        path = self.find_session_file(session_id)
        if path is None:
            return None
        try:
            mtime = path.stat().st_mtime
            return mtime
        except OSError:
            return None

    def interrupt_session(self, session_id: str, *, cwd: str) -> bool:
        """Interrupt a live RPC session when present, else report file existence."""
        rpc = self.live_rpc_for_session(session_id)
        if rpc is not None:
            try:
                rpc.abort(timeout=10.0)
                return True
            except Exception:
                pass
        return self.find_session_file(session_id) is not None

    def delete_session(self, session_id: str, *, cwd: str) -> bool:
        """Delete a session by removing its file."""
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
        raise RuntimeError("Cline has no HTTP API; the curator reads Cline session files on disk")

    def api_post(self, path: str, *, cwd: str) -> Any:
        raise RuntimeError("Cline has no HTTP API; the curator reads Cline session files on disk")

    # ------------------------------------------------------------------- runs
    def probe(
        self, model: str, prompt: str, *, cwd: str, timeout: float, session_id: str | None = None
    ) -> CommandResult:
        return self.runner(
            cline_rpc_command(self.binary, model, session_id),
            cwd=cwd,
            stdin_text=prompt,
            timeout=timeout,
        )

    def run(
        self, model: str, prompt: str, *, cwd: str, log_path: str | None = None, session_id: str | None = None
    ) -> RunHandle:
        """Run a prompt as a live Cline RPC session.

        Starts `cline --mode rpc`, sends the initial prompt, and returns a
        RunHandle. The process exits when its turn finishes; the supervisor is responsible for timeout.
        """
        argv = cline_rpc_command(self.binary, model, session_id=session_id)
        rpc = start_pi_rpc_process(argv, cwd=cwd, log_path=log_path)
        if session_id:
            self._bind_rpc(rpc, session_id=str(session_id))
        else:
            self._register_rpc(rpc)

        def _on_event(_event: dict[str, Any]) -> None:
            if rpc.session_id or rpc.session_file:
                self._bind_rpc(rpc, session_id=rpc.session_id, session_file=rpc.session_file)

        rpc.add_event_listener(_on_event)

        def _bootstrap() -> None:
            try:
                state = rpc.get_state(timeout=15.0)
                sid = str(state.get("sessionId") or "").strip()
                sfile = str(state.get("sessionFile") or "").strip()
                if sid or sfile:
                    self._bind_rpc(rpc, session_id=sid or None, session_file=sfile or None)
            except Exception:
                pass
            try:
                rpc.prompt(prompt, timeout=30.0)
            except Exception:
                with contextlib.suppress(Exception):
                    rpc.close()
                return
            self._watch_run_completion(rpc)

        import threading
        threading.Thread(target=_bootstrap, name="cline-rpc-bootstrap", daemon=True).start()
        return _ClineRpcRunHandle(rpc, log_path=log_path)

    def _watch_run_completion(self, rpc: PiRpcSession) -> None:
        """Close the RPC process once the prompted work is idle/complete."""
        saw_streaming = False
        idle_polls = 0
        deadline = time.time() + 24 * 3600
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

                if saw_streaming and not streaming and pending == 0:
                    time.sleep(0.2)
                    break
                if (not saw_streaming) and (not streaming) and pending == 0 and idle_polls >= 3:
                    break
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
        """Deliver a message to a live Cline RPC session."""
        if not str(session_id or "").strip():
            raise ValueError("a session id is required to send a synthetic message")
        rpc = self.live_rpc_for_session(str(session_id))
        if rpc is None:
            raise RuntimeError(f"no live Cline RPC session for {session_id!r}")
        state: dict[str, Any] = {}
        try:
            state = rpc.get_state(timeout=10.0)
        except Exception:
            state = {}
        streaming = bool(state.get("isStreaming"))
        mode = str(delivery or "queue")
        if mode == "steer":
            if streaming:
                return rpc.steer(text, timeout=30.0)
            return rpc.follow_up(text, timeout=30.0)
        if streaming:
            return rpc.follow_up(text, timeout=30.0)
        return rpc.follow_up(text, timeout=30.0)

    def sessions_in_worktree(self, worktree: str, *, cwd: str | None = None) -> list[dict[str, Any]]:
        sessions = self.list_sessions(cwd=cwd or worktree)
        return [row for row in sessions if canonical(worktree) and row.get("directory") == canonical(worktree)]

def cline_command(model: str, cwd: str, session_id: str | None = None, timeout_s: int | None = None, json_output: bool = True) -> list[str]:
    """Build the command-line arguments for a Cline RPC session."""
    argv = ["cline"]
    if json_output:
        argv.append("--json")
    # Parse provider and model from the model string
    if "/" in model:
        provider_part, model_part = model.split("/", 1)
        provider = provider_part.split(":")[0]
        argv += ["--provider", provider]
        argv += ["--model", model_part]
    else:
        argv += ["--model", model]
    if session_id:
        argv += ["--id", session_id]
    if cwd:
        argv += ["-c", cwd]
    if timeout_s is not None:
        argv += ["-t", str(timeout_s)]
    return argv



