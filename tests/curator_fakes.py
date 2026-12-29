"""Fake harness, clock, and launcher builders for curator tests.

Hermetic by construction: no test in the curator suite opens a socket. The
fakes mirror the OpenCode API shapes the real transport parses (session
``location.directory``, ``time.updated`` in milliseconds, message ``parts``).
"""

from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path
from typing import Any

from curator.harness import CommandResult


class FakeHandle:
    """A launched run whose exit code arrives after a scripted number of polls."""

    def __init__(self, exit_after: int | None = 1, exit_code: int = 0) -> None:
        self.exit_after = exit_after
        self.exit_code = exit_code
        self.polls = 0
        self.terminated = False

    def poll(self) -> int | None:
        self.polls += 1
        if self.exit_after is None or self.polls < self.exit_after:
            return None
        return self.exit_code

    def wait(self, timeout: float | None = None) -> int:
        return self.exit_code

    def terminate(self) -> None:
        self.terminated = True


class FakeHarness:
    """Scriptable harness client: sessions, messages, interrupts, probes."""

    def __init__(self, worktree: str = "") -> None:
        self.worktree = worktree
        self.sessions: list[dict[str, Any]] = []
        self.messages: dict[str, dict[str, Any]] = {}
        self.interrupted: list[str] = []
        self.deleted: list[str] = []
        self.probes: list[tuple[str, str, str]] = []
        self.api_gets: list[str] = []
        self.api_posts: list[dict[str, Any]] = []
        self.synthetic: list[dict[str, Any]] = []
        self.next_message_id = 0
        # Chat history surface (curator/chat.py): a per-session message list,
        # the calls made against it, and a flag that simulates an unreachable
        # harness.
        self.chat_history: dict[str, list[dict[str, Any]]] = {}
        self.recent_message_calls: list[dict[str, Any]] = []
        self.fail_recent_messages = False

    # ------------------------------------------------------------------ setup
    def add_session(self, session_id: str, directory: str | None = None, updated_epoch: float | None = None) -> None:
        epoch = updated_epoch if updated_epoch is not None else time.time()
        self.sessions.append(
            {
                "id": session_id,
                "location": {"directory": directory or self.worktree},
                "time": {
                    "updated": int(epoch * 1000),
                    "created": int(epoch * 1000),
                },
            }
        )

    def set_message(self, session_id: str, parts: list[dict[str, Any]], age_s: float = 0.0) -> str:
        self.next_message_id += 1
        message_id = f"msg_{self.next_message_id}"
        self.messages[session_id] = {"id": message_id, "parts": parts}
        return message_id

    def grow_message(self, session_id: str, parts: list[dict[str, Any]]) -> str:
        return self.set_message(session_id, parts)

    @staticmethod
    def text_part(text: str) -> dict[str, Any]:
        return {"type": "text", "text": text}

    @staticmethod
    def reasoning_part(text: str) -> dict[str, Any]:
        return {"type": "reasoning", "text": text}

    @staticmethod
    def running_shell_tool(seconds: float, started_at: float | None = None) -> dict[str, Any]:
        start_ms = int(((started_at if started_at is not None else time.time()) - seconds) * 1000)
        return {
            "type": "tool",
            "tool": "bash",
            "state": {"status": "running", "input": {"command": "pytest"}, "time": {"start": start_ms}},
        }

    @staticmethod
    def running_task_tool(seconds: float) -> dict[str, Any]:
        return {
            "type": "tool",
            "tool": "task",
            "state": {"status": "running", "input": {}, "output": "", "time": {"start": int((time.time() - seconds) * 1000)}},
        }

    # ----------------------------------------------------------------- client
    def api_get(self, path: str, *, cwd: str) -> Any:
        self.api_gets.append(path)
        if path == "/api/session":
            return {"data": list(self.sessions)}
        if path.startswith("/api/session/") and path.endswith("/message?limit=1"):
            session_id = path.split("/")[3]
            message = self.messages.get(session_id)
            return {"data": [message] if message else []}
        if path.startswith("/api/session/"):
            session_id = path.split("/")[3]
            for session in self.sessions:
                if session["id"] == session_id:
                    return {"data": session}
            return None
        if path == "/api/model":
            default = {"data": [{"id": "opencode/deepseek-v4.1-flash-free", "context": 131072}]}
            return getattr(self, "api_data", default)
        return None

    def api_post(self, path: str, *, cwd: str, body: dict[str, Any] | None = None) -> Any:
        self.api_posts = getattr(self, "api_posts", [])
        self.api_posts.append({"path": path, "cwd": cwd, "body": body})
        return {"data": {}}

    def send_synthetic_message(
        self,
        session_id: str,
        *,
        cwd: str | None = None,
        text: str,
        message_id: str,
        description: str = "Curator reminder",
        metadata: dict[str, Any] | None = None,
        delivery: str = "queue",
        resume: bool = True,
    ) -> Any:
        """Record one synthetic delivery; the notifier's OpenCode adapter."""
        self.synthetic = getattr(self, "synthetic", [])
        self.synthetic.append(
            {
                "session_id": session_id,
                "cwd": cwd,
                "text": text,
                "message_id": message_id,
                "description": description,
                "metadata": metadata,
                "delivery": delivery,
                "resume": resume,
            }
        )
        return {"data": {}}

    def list_sessions(self, *, cwd: str) -> list[dict[str, Any]]:
        return list(self.sessions)

    def sessions_in_worktree(self, cwd: str) -> list[dict[str, Any]]:
        """Sessions whose stored directory matches cwd (like the real harness)."""
        result = []
        for session in self.sessions:
            loc = session.get("location") or {}
            if loc.get("directory") == cwd:
                result.append(session)
        return result

    def all_messages(self, session_id: str, *, cwd: str) -> list[dict[str, Any]]:
        """Return stored chat history as message dicts with type/content/outcome."""
        return list(self.chat_history.get(session_id, []))

    def session_detail(self, session_id: str, *, cwd: str) -> dict[str, Any] | None:
        for session in self.sessions:
            if session["id"] == session_id:
                return session
        return None

    def last_message(self, session_id: str, *, cwd: str) -> dict[str, Any] | None:
        return self.messages.get(session_id)

    def recent_messages(self, session_id: str, *, cwd: str, limit: int = 40) -> list[dict[str, Any]]:
        """Scripted chat history: the newest ``limit`` stored messages."""
        self.recent_message_calls.append({"session_id": session_id, "cwd": cwd, "limit": limit})
        if self.fail_recent_messages:
            raise RuntimeError("opencode server is not reachable")
        history = list(self.chat_history.get(session_id, []))
        if limit and limit > 0:
            history = history[-limit:]
        return history

    def interrupt_session(self, session_id: str, *, cwd: str) -> bool:
        self.interrupted.append(session_id)
        self.sessions = [session for session in self.sessions if session["id"] != session_id]
        return True

    def delete_session(self, session_id: str, *, cwd: str) -> bool:
        self.deleted.append(session_id)
        self.sessions = [session for session in self.sessions if session["id"] != session_id]
        return True

    def probe(self, model: str, prompt: str, *, cwd: str, timeout: float, session_id: str = "") -> CommandResult:
        self.probes.append((model, prompt, session_id))
        if getattr(self, "probe_responses", None):
            return self.probe_responses.pop(0)
        return CommandResult(["probe"], 0, "OK\n", "")

    def run(self, model: str, prompt: str, *, cwd: str, log_path: str | None = None,
            session_id: str | None = None) -> FakeHandle:
        self.runs = getattr(self, "runs", [])
        self.runs.append({"model": model, "session_id": session_id})
        return FakeHandle(exit_after=1)


def seed_route(store: Any, route_id: str = "r1", provider_id: str = "opencode",
               native_id: str = "opencode/flint-40b-free", **overrides: Any) -> dict[str, Any]:
    """Insert a minimal provider/model/route chain, so probes can reference it."""
    from curator.store import utc_now_iso

    stamp = utc_now_iso()
    model_id = str(overrides.get("model_id") or f"model_{route_id}")
    store.execute(
        "INSERT OR IGNORE INTO providers (id, adapter, account_group, privacy_class, config_version, created_at)"
        " VALUES (?, 'opencode_cli', 'account:opencode', 'hosted', 1, ?)",
        (provider_id, stamp),
    )
    store.execute(
        "INSERT OR IGNORE INTO models (id, family, snapshot, created_at) VALUES (?, ?, '', ?)",
        (model_id, native_id.split("/")[-1], stamp),
    )
    row = {
        "id": route_id,
        "provider_id": provider_id,
        "model_id": model_id,
        "native_id": native_id,
        "first_seen_at": stamp,
        "last_seen_at": stamp,
    }
    row.update(overrides)
    row["model_id"] = model_id
    columns = ", ".join(row)
    marks = ", ".join("?" for _ in row)
    store.execute(f"INSERT OR REPLACE INTO routes ({columns}) VALUES ({marks})", tuple(row.values()))
    return store.fetchone("SELECT * FROM routes WHERE id=?", (route_id,))


def seed_probe_ok(store: Any, route_id: str) -> None:
    """Record passing text and tool-call probes, so a route is job eligible."""
    from curator.probes import PROBE_VERSION
    from curator.store import new_id, utc_now_iso

    stamp = utc_now_iso()
    for tier in ("text", "tool_call"):
        store.execute(
            "INSERT INTO probes (id, route_id, tier, started_at, latency_ms, state, error_code,"
            " sanitized_error, reset_at, request_class, probe_version) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            (new_id("probe"), route_id, tier, stamp, 5, "ok", None, None, None,
             "one_line_text", PROBE_VERSION),
        )


class FakeHttpResponse:
    """A stand-in for an HTTP response, so no test opens a socket."""

    def __init__(self, status: int, body: str, headers: dict[str, str] | None = None) -> None:
        self.status = status
        self.body = body
        self.headers = headers or {}


class StubbornHarness(FakeHarness):
    """A harness whose sessions ignore interrupts: a duplicate writer."""

    def interrupt_session(self, session_id: str, *, cwd: str) -> bool:
        self.interrupted.append(session_id)
        return False


class FakeOnlineProvider:
    """A stand-in for ``online_providers.OnlineModelProvider``."""

    def __init__(self, models: list[dict[str, Any]]) -> None:
        self._models = models

    def get_available_models(self) -> list[dict[str, Any]]:
        return [dict(model) for model in self._models]


class Clock:
    """A controllable wall clock for watchdog and cadence tests."""

    def __init__(self, start: float | None = None) -> None:
        self.now = start if start is not None else time.time()

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def scripted_launcher(behaviors: list[Any]):
    """Build a launcher that returns one scripted behavior per attempt.

    A behavior is a ``FakeHandle`` or a callable ``(entry, prompt, resume,
    state) -> handle``, so a test can script a stall followed by a success.
    """
    calls: list[dict[str, Any]] = []

    def launcher(entry: Any, prompt: str, resume: bool, state: Any) -> Any:
        index = len(calls)
        calls.append({"entry": entry, "prompt": prompt, "resume": resume, "state": state})
        if index >= len(behaviors):
            return FakeHandle(exit_after=1)
        behavior = behaviors[index]
        if callable(behavior) and not isinstance(behavior, FakeHandle):
            return behavior(entry, prompt, resume, state)
        return behavior

    launcher.calls = calls  # type: ignore[attr-defined]
    return launcher


def write_worker_report(job_dir: Path, *, commit_sha: str, background_processes: list[str] | None = None,
                        checklist: list[dict[str, Any]] | None = None, files_changed: list[str] | None = None,
                        test_counts: dict[str, int] | None = None,
                        ended_because: str = "complete") -> Path:
    """Write the structured worker report the supervisor requires for DONE."""
    report = {
        "commit_sha": commit_sha,
        "test_counts": test_counts if test_counts is not None else {"pytest": 12},
        "checklist": checklist if checklist is not None else [{"item": "fix", "status": "done"}],
        "background_processes": background_processes or [],
        "files_changed": files_changed if files_changed is not None else ["a.py"],
        "remaining_issues": [],
        "ended_because": ended_because,
    }
    job_dir.mkdir(parents=True, exist_ok=True)
    path = job_dir / "report.json"
    path.write_text(json.dumps(report), encoding="utf-8")
    return path


def init_worktree(path: Path) -> str:
    """A real git worktree: the supervisor verifies against real git state."""
    path.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init", "-q", str(path)], check=True)
    subprocess.run(["git", "config", "user.email", "curator@example.invalid"], cwd=path, check=True)
    subprocess.run(["git", "config", "user.name", "Curator Test"], cwd=path, check=True)
    (path / "base.txt").write_text("base\n", encoding="utf-8")
    subprocess.run(["git", "add", "-A"], cwd=path, check=True)
    subprocess.run(["git", "commit", "-qm", "base"], cwd=path, check=True)
    # Origin remote plus an origin/main ref so the origin/merge-base worktree
    # preflight can resolve in tests just as it does on real host-linked worktrees.
    subprocess.run(["git", "branch", "-m", "main"], cwd=path, check=True)
    subprocess.run(["git", "remote", "add", "origin", str(path)], cwd=path, check=True)
    subprocess.run(["git", "push", "-q", "origin", "main"], cwd=path, check=True)
    return str(path)


def git_head(worktree: str) -> str:
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=worktree, capture_output=True, text=True, check=True
    )
    return result.stdout.strip()


def commit_file(worktree: str, name: str, content: str, message: str) -> str:
    Path(worktree, name).write_text(content, encoding="utf-8")
    subprocess.run(["git", "add", "-A"], cwd=worktree, check=True)
    subprocess.run(["git", "commit", "-qm", message], cwd=worktree, check=True)
    return git_head(worktree)


def route_row(native_id: str, **overrides: Any) -> dict[str, Any]:
    """A catalog-like route row for policy and router tests."""
    row: dict[str, Any] = {
        "id": f"route_{native_id.replace('/', '_')}",
        "provider_id": native_id.split("/")[0].replace("-", "_"),
        "native_id": native_id,
        "display_name": native_id,
        "access_type": "api",
        "free": not native_id.startswith("openrouter/deepseek/deepseek-v4.1-flash-1017"),
        "price_in_microusd": None,
        "price_out_microusd": None,
        "price_observed_at": None,
        "quota_group": f"quota:{native_id.split('/')[0]}",
        "concurrency_group": f"account:{native_id.split('/')[0]}",
        "privacy_class": "hosted",
        "context_tokens": 131072,
        "context_provenance": "reported",
        "tool_support": 1,
        "vision": 0,
        "modalities_json": '["text"]',
        "enabled": 1,
        "deny_reason": None,
        "tombstoned": 0,
        "family": native_id.split("/")[-1],
        "snapshot": "",
        "output_tokens": None,
        "provenance_json": "{}",
        "model_id": f"model_{native_id.replace('/', '_')}",
    }
    row.update(overrides)
    return row


def local_route_row(native_id: str = "qwen3-30b--q4_k_m", **overrides: Any) -> dict[str, Any]:
    row = route_row(native_id, privacy_class="local", free=1, access_type="local", provider_id="local_proxy")
    row.update(overrides)
    return row


def probe_states_for(routes: list[dict[str, Any]], *, text_state: str = "ok", tool_state: str = "ok") -> dict[str, Any]:
    from curator.probes import RouteProbeState

    states: dict[str, Any] = {}
    for route in routes:
        state = RouteProbeState(route_id=str(route["id"]))
        state.text_state = text_state
        state.tool_state = tool_state
        state.text_at = time.time()
        state.tool_at = time.time()
        states[str(route["id"])] = state
    return states


def seed_catalog(store: Any, routes: list[dict[str, Any]]) -> None:
    """Insert a minimal provider/model/route chain for multiple routes."""
    for route in routes:
        seed_route(
            store,
            str(route["id"]),
            provider_id=str(route["provider_id"]),
            native_id=str(route["native_id"]),
            model_id=str(route["model_id"]),
            free=route.get("free", 1),
            privacy_class=route.get("privacy_class", "hosted"),
            context_tokens=route.get("context_tokens", 131072),
        )
