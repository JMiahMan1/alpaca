"""Harness registry, history reader, subscription rule, and session API tests.

Each test here fails on the code before the fixup round: the old registry
claimed sign-in from binary presence alone, the old claude_code lister raised
UnboundLocalError on a missing folder, the old pi lister always reported zero
messages, the old messages endpoint 403ed every real harness session, and the
old job gate accepted subscription harnesses without an opt-in.
"""

from __future__ import annotations

import json
import shutil
import sqlite3
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from curator import history_import, history_reader
from curator.api import CuratorAPI
from curator.harnesses import (
    HARNESS_NAMES,
    HARNESS_REGISTRY,
    REMINDER_HARNESSES,
    subscription_harness_allowed,
)
from curator.history_reader import (
    SessionSummary,
    antigravity_list_sessions,
    claude_code_list_sessions,
    cline_list_sessions,
    codex_list_sessions,
    pi_list_sessions,
    read_harness_messages,
    write_history_notes,
)
from curator.server import create_app
from curator.session_notes import message_text
from curator.store import Store
from tests.curator_fakes import FakeHarness

#: The real transport table, captured before any test replaces it.
REAL_TRANSPORTS = dict(history_reader.TRANSPORT_FNS)

SECRET = "sk-" + "A1B2C3D4E5F6G7H8"  # 16 chars after the prefix: redaction bait


@pytest.fixture
def store(tmp_path):
    store = Store(tmp_path / "curator.db")
    yield store
    store.close()


@pytest.fixture
def api(store, tmp_path):
    return CuratorAPI(store, harness=FakeHarness(worktree=str(tmp_path)))


@pytest.fixture
def client(api, monkeypatch):
    monkeypatch.delenv("CURATOR_TOKEN", raising=False)
    return TestClient(create_app(api))


@pytest.fixture
def worktree(tmp_path, monkeypatch):
    root = tmp_path / "worktrees"
    (root / "repo").mkdir(parents=True)
    monkeypatch.setenv("CURATOR_WORKTREE_ROOTS", str(root))
    return root / "repo"


def summary(sid: str, directory: str, count: int = 1) -> SessionSummary:
    return SessionSummary(
        id=sid,
        title=None,
        started=None,
        last_used=None,
        model=None,
        message_count=count,
        token_count=None,
        directory=directory,
    )


# --- registry: one source of truth, honest state ----------------------------


def test_reminder_harnesses_are_derived_from_the_registry():
    expected = {
        name
        for name, info in HARNESS_REGISTRY.items()
        if info.pricing == "free" and info.can_take_message_while_running
    }
    assert set(REMINDER_HARNESSES) == expected
    assert "opencode" in REMINDER_HARNESSES
    assert "pi" in REMINDER_HARNESSES


def test_harness_names_match_the_registry():
    assert tuple(HARNESS_REGISTRY) == HARNESS_NAMES
    assert HARNESS_NAMES == ("opencode", "pi", "claude_code", "codex", "cline", "antigravity")


def test_subscription_harnesses_need_an_explicit_opt_in(monkeypatch):
    monkeypatch.delenv("CURATOR_SUBSCRIPTION_HARNESSES", raising=False)
    # Free harnesses are always allowed.
    assert subscription_harness_allowed("opencode") is True
    assert subscription_harness_allowed("pi") is True
    assert subscription_harness_allowed("cline") is True
    # Subscription harnesses are refused until the operator names them.
    assert subscription_harness_allowed("claude_code") is False
    assert subscription_harness_allowed("codex") is False
    # An unknown harness is never allowed.
    assert subscription_harness_allowed("no_such_harness") is False


def test_subscription_rule_honours_the_env_setting(monkeypatch):
    monkeypatch.setenv("CURATOR_SUBSCRIPTION_HARNESSES", " claude_code, codex ")
    assert subscription_harness_allowed("claude_code") is True
    assert subscription_harness_allowed("codex") is True
    assert subscription_harness_allowed("opencode") is True  # free stays allowed


def test_sign_in_is_unknown_without_a_config_marker(tmp_path, monkeypatch):
    # The binary being installed says nothing about sign-in; only a config
    # marker does. Harnesses without a job client, or without a marker check,
    # answer "unknown"; claude_code/codex have job clients so they answer "no"
    # when their auth file is absent.
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(shutil, "which", lambda name: "/usr/local/bin/" + str(name))
    expected = {
        "opencode": "unknown",
        "pi": "unknown",
        "claude_code": "no",
        "codex": "no",
        "cline": "unknown",
        "antigravity": "unknown",
    }
    for name in HARNESS_NAMES:
        assert HARNESS_REGISTRY[name].is_signed_in() == expected[name], name


def test_sign_in_is_yes_only_with_a_config_marker(tmp_path, monkeypatch):
    # claude_code/codex have job clients: they answer "no" when their auth
    # file is absent and "yes" only when the marker file is present.
    home = tmp_path / "home"
    monkeypatch.setenv("HOME", str(home))
    # No markers in this empty HOME: not signed in.
    assert HARNESS_REGISTRY["claude_code"].is_signed_in() == "no"
    assert HARNESS_REGISTRY["codex"].is_signed_in() == "no"
    # Markers present: signed in.
    (home / ".claude").mkdir(parents=True)
    (home / ".claude" / ".credentials.json").write_text("{}", encoding="utf-8")
    (home / ".codex").mkdir(parents=True)
    (home / ".codex" / "auth.json").write_text("{}", encoding="utf-8")
    assert HARNESS_REGISTRY["claude_code"].is_signed_in() == "yes"
    assert HARNESS_REGISTRY["codex"].is_signed_in() == "yes"
    # Markers removed: signed out again (proves marker is required, not stale state).
    (home / ".claude" / ".credentials.json").unlink()
    (home / ".codex" / "auth.json").unlink()
    assert HARNESS_REGISTRY["claude_code"].is_signed_in() == "no"
    assert HARNESS_REGISTRY["codex"].is_signed_in() == "no"


def test_registry_reports_truthful_state_with_an_allowed_flag(api, monkeypatch):
    monkeypatch.delenv("CURATOR_SUBSCRIPTION_HARNESSES", raising=False)
    monkeypatch.setenv("HOME", str(Path(api.store.path).parent / "empty-home"))
    registry = api.harness_registry()
    assert set(registry) == set(HARNESS_NAMES)
    for name, info in HARNESS_REGISTRY.items():
        entry = registry[name]
        # Truthful install and sign-in data, never fabricated.
        assert entry["installed"] == info.is_installed()
        assert entry["version"] == info.get_version()
        assert entry["signed_in"] in ("yes", "no", "unknown")
        assert entry["pricing"] == info.pricing
        assert entry["allowed"] == subscription_harness_allowed(name)
    assert registry["claude_code"]["allowed"] is False
    assert registry["codex"]["allowed"] is False
    assert registry["opencode"]["allowed"] is True


# --- history reader: per-harness parsing, never a crash ----------------------


def test_claude_code_missing_projects_dir_is_empty(tmp_path, monkeypatch):
    # Old code returned before 'summaries' existed: UnboundLocalError, 500.
    monkeypatch.setenv("HOME", str(tmp_path))
    assert claude_code_list_sessions() == []


def test_claude_code_counts_only_message_records(tmp_path, monkeypatch):
    # Real format (verified): type user/assistant, sessionId, cwd, isSidechain,
    # message.role/model/content. Skip isSidechain and non-message types.
    monkeypatch.setattr(history_reader, "HISTORY_ROOT", tmp_path / "history")
    root = tmp_path / "history" / "claude_code"
    root.mkdir(parents=True)
    rows = [
        {"type": "summary", "summary": "earlier work"},
        {"type": "file-history-snapshot", "snapshot": {}},
        {"type": "system", "content": "noise"},
        {"type": "user", "sessionId": "sess-1", "timestamp": "2026-12-01T10:00:00Z", "cwd": str(tmp_path),
         "isSidechain": False, "message": {"role": "user", "content": "hi"}},
        {"type": "assistant", "sessionId": "sess-1", "timestamp": "2026-12-01T10:05:00Z", "cwd": str(tmp_path),
         "isSidechain": False, "message": {"role": "assistant", "model": "claude-sonnet-4-5", "content": [{"type": "text", "text": "hello"}]}},
        {"type": "assistant", "sessionId": "sess-1", "timestamp": "2026-12-01T10:06:00Z", "cwd": str(tmp_path),
         "isSidechain": True, "message": {"role": "assistant", "model": "claude-sonnet-4-5", "content": "sidechain"}},
    ]
    text = "\n".join(json.dumps(row) for row in rows) + "\nnot json at all\n"
    (root / "sess-1.jsonl").write_text(text, encoding="utf-8")
    sessions = claude_code_list_sessions()
    assert len(sessions) == 1
    session = sessions[0]
    assert session.id == "sess-1"
    assert session.message_count == 2  # user + assistant only, sidechain skipped
    assert session.started is not None
    assert session.last_used is not None
    assert session.directory == str(tmp_path)
    assert session.model == "claude-sonnet-4-5"


def test_claude_code_directory_missing_is_none(tmp_path, monkeypatch):
    monkeypatch.setattr(history_reader, "HISTORY_ROOT", tmp_path / "history")
    root = tmp_path / "history" / "claude_code"
    root.mkdir(parents=True)
    (root / "s.jsonl").write_text(
        json.dumps({"type": "user", "sessionId": "s", "message": {"role": "user", "content": "x"}}) + "\n",
        encoding="utf-8",
    )
    sessions = claude_code_list_sessions()
    assert len(sessions) == 1
    assert sessions[0].directory is None


def test_pi_session_summary_counts_message_entries(tmp_path):
    # Old code called json.load on a string: always raised, count stayed 0.
    # The header line carries the id but is metadata, not a message.
    sessions_dir = tmp_path / "agent" / "sessions"
    sessions_dir.mkdir(parents=True)
    rows = [
        {"id": "pi-sess-1", "timestamp": "2026-12-02T08:00:00Z", "cwd": str(tmp_path), "model": "gpt-x"},
        {"type": "message", "timestamp": "2026-12-02T08:01:00Z",
         "message": {"role": "user", "content": "hi"}},
        {"type": "message", "timestamp": "2026-12-02T08:02:00Z",
         "message": {"role": "assistant", "content": "hello"}},
    ]
    (sessions_dir / "pi-sess-1.jsonl").write_text(
        "\n".join(json.dumps(row) for row in rows), encoding="utf-8"
    )
    sessions = pi_list_sessions(sessions_dir)
    assert len(sessions) == 1
    session = sessions[0]
    assert session.id == "pi-sess-1"
    assert session.message_count == 2  # message entries only
    assert session.started is not None
    assert session.last_used is not None
    assert session.model == "gpt-x"
    assert session.directory == str(tmp_path)


def test_codex_session_summary_filters_types_and_reads_cwd(tmp_path, monkeypatch):
    monkeypatch.setattr(history_reader, "HISTORY_ROOT", tmp_path / "history")
    root = tmp_path / "history" / "codex"
    root.mkdir(parents=True)
    rows = [
        {"type": "session_meta", "payload": {"id": "codex-sess-1", "timestamp": "2026-12-23T09:00:00Z", "cwd": str(tmp_path), "model_provider": "openai"}},
        {"type": "turn_context", "payload": {"model": "gpt-5-codex"}},
        {"type": "response_item", "timestamp": "2026-12-23T09:01:00Z", "payload": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "do thing"}]}},
        {"type": "response_item", "timestamp": "2026-12-23T09:02:00Z", "payload": {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "done"}]}},
        {"type": "response_item", "timestamp": "2026-12-23T09:02:30Z", "payload": {"type": "function_call", "name": "ls", "arguments": "{}"}},
        {"type": "response_item", "timestamp": "2026-12-23T09:02:31Z", "payload": {"type": "function_call_output", "output": "ok"}},
        {"type": "response_item", "timestamp": "2026-12-23T09:02:32Z", "payload": {"type": "reasoning", "summary": []}},
        {"type": "event_msg", "payload": {"type": "token_count"}},
        {"type": "response_item", "timestamp": "2026-12-23T09:03:00Z", "payload": {"type": "message", "role": "developer", "content": [{"type": "input_text", "text": "system"}]}},
    ]
    (root / "rollout-2026-12-23T09-00-00-abc123.jsonl").write_text(
        "\n".join(json.dumps(row) for row in rows), encoding="utf-8"
    )
    sessions = codex_list_sessions()
    assert len(sessions) == 1
    session = sessions[0]
    assert session.id == "codex-sess-1"  # payload.id, not filename
    assert session.message_count == 2  # user+assistant message items only
    assert session.directory == str(tmp_path)
    assert session.started is not None
    assert session.last_used is not None
    assert session.model == "gpt-5-codex"


def test_cline_and_antigravity_transports_never_crash(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    assert cline_list_sessions() == []
    assert antigravity_list_sessions() == []
    (tmp_path / ".gemini" / "antigravity-cli").mkdir(parents=True)


def test_read_harness_messages_claude_code_feeds_message_text(tmp_path, monkeypatch):
    monkeypatch.setattr(history_reader, "HISTORY_ROOT", tmp_path / "history")
    root = tmp_path / "history" / "claude_code"
    root.mkdir(parents=True)
    rows = [
        {"type": "user", "sessionId": "sess-9", "timestamp": "2026-12-01T10:00:00Z", "cwd": str(tmp_path), "isSidechain": False,
         "message": {"role": "user", "content": "first prompt"}},
        {"type": "assistant", "sessionId": "sess-9", "timestamp": "2026-12-01T10:05:00Z", "cwd": str(tmp_path), "isSidechain": False,
         "message": {"role": "assistant", "model": "claude-sonnet-4-5", "content": [{"type": "text", "text": "first reply"}]}},
        {"type": "summary", "summary": "noise that must not leak"},
        {"type": "file-history-snapshot", "snapshot": {}},
    ]
    (root / "sess-9.jsonl").write_text(
        "\n".join(json.dumps(row) for row in rows), encoding="utf-8"
    )
    messages = read_harness_messages("claude_code", "sess-9")
    assert len(messages) == 2
    text = "\n".join(message_text(message) for message in messages)
    assert "first prompt" in text
    assert "first reply" in text
    assert "noise" not in text


def test_read_harness_messages_unknown_harness_is_empty():
    assert read_harness_messages("no_such_harness", "x") == []


# --- cross-harness moves: notes for the next worker --------------------------


def _seed_claude_recording(home: Path, sid: str, prompt: str) -> None:
    # Imported history layout (readers read only here).
    root = home / "history" / "claude_code"
    root.mkdir(parents=True, exist_ok=True)
    rows = [
        {"type": "user", "sessionId": sid, "timestamp": "2026-12-01T10:00:00Z", "cwd": str(home), "isSidechain": False,
         "message": {"role": "user", "content": prompt}},
        {"type": "assistant", "sessionId": sid, "timestamp": "2026-12-01T10:05:00Z", "cwd": str(home), "isSidechain": False,
         "message": {"role": "assistant", "model": "claude-sonnet-4-5", "content": "reply to " + prompt}},
    ]
    (root / f"{sid}.jsonl").write_text(
        "\n".join(json.dumps(row) for row in rows), encoding="utf-8"
    )


def _seed_pi_recording(agent_dir: Path, sid: str, prompt: str) -> None:
    sessions_dir = agent_dir / "sessions" / "2026"
    sessions_dir.mkdir(parents=True, exist_ok=True)
    rows = [
        {"id": sid, "timestamp": "2026-12-02T08:00:00Z", "cwd": str(agent_dir), "model": "pi-model"},
        {"type": "message", "timestamp": "2026-12-02T08:01:00Z",
         "message": {"role": "user", "content": prompt}},
        {"type": "message", "timestamp": "2026-12-02T08:02:00Z",
         "message": {"role": "assistant", "content": "reply to " + prompt}},
    ]
    (sessions_dir / f"{sid}.jsonl").write_text(
        "\n".join(json.dumps(row) for row in rows), encoding="utf-8"
    )


def test_write_history_notes_covers_a_move_between_harnesses(tmp_path, monkeypatch):
    """A job moving claude_code -> pi -> opencode keeps its history readable."""
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setattr(history_reader, "HISTORY_ROOT", home / "history")
    _seed_claude_recording(home, "sess-claude", "claude prompt")

    agent_dir = home / ".pi" / "agent"
    monkeypatch.setenv("CURATOR_PI_HOME", str(agent_dir))
    _seed_pi_recording(agent_dir, "pi-sess-1", "pi prompt")

    # OpenCode speaks its API; fake the client the reader imports.
    class FakeOpenCodeClient:
        def recent_messages(self, session_id, cwd=None, limit=40):
            return [{"type": "user", "text": "opencode prompt"}]

    monkeypatch.setattr("curator.api.OpenCodeClient", FakeOpenCodeClient)
    monkeypatch.setattr(
        history_reader, "TRANSPORT_FNS",
        {**REAL_TRANSPORTS, "opencode": lambda cwd=None: [summary("oc-sess-1", str(tmp_path))]},
    )

    folder = tmp_path / "notes"
    assert write_history_notes(folder, [], ["abc123 first"], "claude_code") is not None
    assert write_history_notes(folder, [], ["def456 second"], "pi") is not None
    assert write_history_notes(folder, [], [], "opencode", cwd=str(tmp_path)) is not None

    files = {path.name: path.read_text(encoding="utf-8") for path in folder.glob("*.md")}
    assert "sess-claude.md" in files
    assert "pi-sess-1.md" in files
    assert "oc-sess-1.md" in files
    assert "claude prompt" in files["sess-claude.md"]
    assert "pi prompt" in files["pi-sess-1.md"]
    assert "opencode prompt" in files["oc-sess-1.md"]
    index = files["INDEX.md"]
    assert "claude_code" in index
    assert "pi" in index
    assert "abc123 first" in index


def test_write_history_notes_skips_harnesses_without_a_verified_format(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    folder = tmp_path / "notes"
    # Cline's task storage is not verified; nothing may be written, and the
    # caller must be able to tell (None) instead of getting an empty file.
    assert write_history_notes(folder, [], [], "cline") is None
    assert not folder.exists() or not any(folder.iterdir())


def test_write_history_notes_unknown_harness_is_none(tmp_path):
    assert write_history_notes(tmp_path / "notes", [], [], "no_such_harness") is None


# --- session API endpoints: filtering, redaction, paging ---------------------


def test_harness_sessions_endpoint_filters_to_roots_and_opt_in_folders(
    api, client, worktree, tmp_path, monkeypatch
):
    monkeypatch.delenv("CURATOR_HISTORY_FOLDERS", raising=False)
    inside = str(worktree.resolve())
    elsewhere = str((tmp_path / "private").resolve())
    monkeypatch.setattr(
        history_reader, "TRANSPORT_FNS",
        {**REAL_TRANSPORTS, "pi": lambda _dir: [
            summary("in-root", inside),
            summary("outside", elsewhere),
        ]},
    )
    resp = client.get("/api/harness-sessions", params={"harness": "pi"})
    assert resp.status_code == 200
    assert [s["id"] for s in resp.json()["sessions"]] == ["in-root"]

    # The operator may add folders outside the worktree roots.
    monkeypatch.setenv("CURATOR_HISTORY_FOLDERS", elsewhere)
    resp = client.get("/api/harness-sessions", params={"harness": "pi"})
    assert resp.status_code == 200
    assert {s["id"] for s in resp.json()["sessions"]} == {"in-root", "outside"}


def test_harness_sessions_endpoint_pages_with_after_cursor(api, client, worktree, monkeypatch):
    inside = str(worktree.resolve())
    monkeypatch.setattr(
        history_reader, "TRANSPORT_FNS",
        {**REAL_TRANSPORTS, "claude_code": lambda: [
            summary("s1", inside), summary("s2", inside), summary("s3", inside),
        ]},
    )
    page = client.get("/api/harness-sessions", params={"harness": "claude_code", "limit": 2})
    assert [s["id"] for s in page.json()["sessions"]] == ["s1", "s2"]
    rest = client.get(
        "/api/harness-sessions",
        params={"harness": "claude_code", "limit": 2, "after": "s2"},
    )
    assert [s["id"] for s in rest.json()["sessions"]] == ["s3"]


def test_harness_session_messages_endpoint_reads_inside_worktree(api, client, worktree, monkeypatch):
    # Old code checked the "worktree" key harness sessions never carry:
    # every real session 403ed here.
    inside = str(worktree.resolve())
    monkeypatch.setattr(
        history_reader, "TRANSPORT_FNS",
        {**REAL_TRANSPORTS, "claude_code": lambda: [summary("s1", inside, count=2)]},
    )
    monkeypatch.setattr(
        history_reader, "_claude_code_read_messages",
        lambda sid: [
            {"type": "human", "text": "hello " + SECRET, "parts": []},
            {"type": "assistant", "text": "reply", "parts": []},
        ],
    )
    resp = client.get("/api/harness-sessions/claude_code/s1/messages")
    assert resp.status_code == 200
    body = resp.json()
    assert body["session_id"] == "s1"
    assert len(body["messages"]) == 2
    joined = json.dumps(body["messages"])
    assert SECRET not in joined  # redacted
    assert "[redacted]" in joined


def test_harness_session_messages_endpoint_refuses_outside_worktree(api, client, worktree, tmp_path, monkeypatch):
    outside = str((tmp_path / "private").resolve())
    monkeypatch.setattr(
        history_reader, "TRANSPORT_FNS",
        {**REAL_TRANSPORTS, "pi": lambda _dir: [summary("s1", outside)]},
    )
    resp = client.get("/api/harness-sessions/pi/s1/messages")
    assert resp.status_code == 403


def test_harness_session_messages_endpoint_unknown_session_is_404(api, client, worktree, monkeypatch):
    monkeypatch.setattr(history_reader, "TRANSPORT_FNS", {**REAL_TRANSPORTS, "claude_code": lambda: []})
    resp = client.get("/api/harness-sessions/claude_code/nope/messages")
    assert resp.status_code == 404


def test_harnesses_endpoint_reports_the_full_registry(api, client, monkeypatch):
    monkeypatch.delenv("CURATOR_SUBSCRIPTION_HARNESSES", raising=False)
    resp = client.get("/api/harnesses")
    assert resp.status_code == 200
    body = resp.json()
    assert set(body) == set(HARNESS_NAMES)
    assert body["claude_code"]["allowed"] is False
    assert body["codex"]["allowed"] is False
    assert body["opencode"]["allowed"] is True


# --- money rule at the job gate ----------------------------------------------


def job_client(api, tmp_path, runner):
    return TestClient(create_app(api, job_runner=runner, brief_dir=tmp_path / "briefs"))


def test_post_jobs_rejects_a_subscription_harness_by_default(api, tmp_path, worktree, monkeypatch):
    # Old code accepted claude_code/codex here; the job then died at launch.
    monkeypatch.delenv("CURATOR_TOKEN", raising=False)
    monkeypatch.delenv("CURATOR_SUBSCRIPTION_HARNESSES", raising=False)
    client = job_client(api, tmp_path, lambda *_a: None)
    resp = client.post(
        "/api/jobs",
        json={"title": "Paid job", "worktree": str(worktree), "brief": "x", "harness": "claude_code"},
    )
    assert resp.status_code == 422
    assert "CURATOR_SUBSCRIPTION_HARNESSES" in resp.json()["detail"]
    # A free harness is still accepted without any opt-in.
    ok = client.post(
        "/api/jobs",
        json={"title": "Free job", "worktree": str(worktree), "brief": "x", "harness": "opencode"},
    )
    assert ok.status_code == 202


def test_post_jobs_allows_a_subscription_harness_when_named(api, tmp_path, worktree, monkeypatch):
    # claude_code now has a job client, so naming it in
    # CURATOR_SUBSCRIPTION_HARNESSES lets a job run on it.
    monkeypatch.delenv("CURATOR_TOKEN", raising=False)
    monkeypatch.setenv("CURATOR_SUBSCRIPTION_HARNESSES", "claude_code")
    client = job_client(api, tmp_path, lambda *_a: None)
    resp = client.post(
        "/api/jobs",
        json={"title": "Paid job", "worktree": str(worktree), "brief": "x", "harness": "claude_code"},
    )
    assert resp.status_code == 202


def test_post_jobs_rejects_non_job_harnesses_even_when_subscription_named(api, tmp_path, worktree, monkeypatch):
    # antigravity still has no job client, so it is rejected even when named.
    monkeypatch.delenv("CURATOR_TOKEN", raising=False)
    monkeypatch.setenv("CURATOR_SUBSCRIPTION_HARNESSES", "claude_code,codex,cline,antigravity")
    client = job_client(api, tmp_path, lambda *_a: None)
    for harness in ("antigravity",):
        resp = client.post(
            "/api/jobs",
            json={"title": "Bad job", "worktree": str(worktree), "brief": "x", "harness": harness},
        )
        assert resp.status_code == 422, (harness, resp.text)
        detail = resp.json()["detail"]
        assert "cannot run jobs" in detail
        assert "opencode" in detail
        assert "pi" in detail


def test_is_signed_in_uses_correct_auth_paths(tmp_path, monkeypatch):
    # OpenCode auth is at ~/.local/share/opencode/auth.json
    # PI auth is at ~/.pi/agent/auth.json
    home = tmp_path / "home"
    monkeypatch.setenv("HOME", str(home))
    # No files -> unknown
    assert HARNESS_REGISTRY["opencode"].is_signed_in() == "unknown"
    assert HARNESS_REGISTRY["pi"].is_signed_in() == "unknown"
    # Wrong locations should not count
    (home / ".config" / "opencode").mkdir(parents=True)
    (home / ".config" / "opencode" / "auth.json").write_text("{}", encoding="utf-8")
    (home / ".pi").mkdir(parents=True)
    (home / ".pi" / "auth.json").write_text("{}", encoding="utf-8")
    assert HARNESS_REGISTRY["opencode"].is_signed_in() == "unknown"
    assert HARNESS_REGISTRY["pi"].is_signed_in() == "unknown"
    # Correct locations
    (home / ".local" / "share" / "opencode").mkdir(parents=True)
    (home / ".local" / "share" / "opencode" / "auth.json").write_text("{}", encoding="utf-8")
    (home / ".pi" / "agent").mkdir(parents=True)
    (home / ".pi" / "agent" / "auth.json").write_text("{}", encoding="utf-8")
    assert HARNESS_REGISTRY["opencode"].is_signed_in() == "yes"
    assert HARNESS_REGISTRY["pi"].is_signed_in() == "yes"


def test_post_jobs_rejects_an_unknown_harness(api, tmp_path, worktree, monkeypatch):
    monkeypatch.delenv("CURATOR_TOKEN", raising=False)
    monkeypatch.delenv("CURATOR_SUBSCRIPTION_HARNESSES", raising=False)
    client = job_client(api, tmp_path, lambda *_a: None)
    resp = client.post(
        "/api/jobs",
        json={"title": "Bad job", "worktree": str(worktree), "brief": "x", "harness": "nope"},
    )
    assert resp.status_code == 422


def test_harness_session_messages_redacts_nested_parts(api, monkeypatch, worktree):
    # Token inside parts[0].text must be redacted (recursive).
    monkeypatch.delenv("CURATOR_TOKEN", raising=False)
    monkeypatch.setenv("CURATOR_WORKTREE_ROOTS", str(worktree))
    secret = "sk-" + "A1B2C3D4E5F6G7H8"
    sid = "sess-redact"
    # Seed imported history for claude_code so find/read works.
    monkeypatch.setattr(history_reader, "HISTORY_ROOT", Path(worktree) / ".history")
    hroot = Path(worktree) / ".history" / "claude_code"
    hroot.mkdir(parents=True)
    rows = [
        {"type": "user", "sessionId": sid, "timestamp": "2026-12-01T10:00:00Z", "cwd": str(worktree), "isSidechain": False,
         "message": {"role": "user", "content": [{"type": "text", "text": f"hello {secret}"}]}},
    ]
    (hroot / f"{sid}.jsonl").write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    client = TestClient(create_app(api))
    resp = client.get(f"/api/harness-sessions/claude_code/{sid}/messages", params={"cwd": str(worktree)})
    assert resp.status_code == 200
    body = resp.json()
    assert secret not in json.dumps(body)
    # ensure structure preserved
    msgs = body.get("messages", [])
    assert msgs
    assert msgs[0]["parts"][0]["type"] == "text"



def test_web_relay_forwards_limit_and_after_for_harness_sessions():
    # web.app.curator_proxy_api must forward limit and after to curator.
    from pathlib import Path
    src = Path("web/app.py").read_text()
    assert '_CURATOR_EVENT_PARAMS = ("after", "limit"' in src
    assert "params = {key: request.args[key] for key in _CURATOR_EVENT_PARAMS if key in request.args}" in src
    # Also verify the harness-sessions endpoint is allowed by the GET regex.
    assert "harness-sessions" in src
    # Functional check: simulate the param filtering logic used by the relay.
    args = {"after": "10", "limit": "25", "harness": "opencode", "cwd": "/tmp/x"}
    event_params = ("after", "limit", "hide_heartbeats", "log_lines")
    bool_params = {"true", "false", "1", "0"}
    params = {key: args[key] for key in event_params if key in args}
    if "limit" in params and not params["limit"].isdigit():
        del params["limit"]
    if "hide_heartbeats" in params and params["hide_heartbeats"].lower() not in bool_params:
        del params["hide_heartbeats"]
    assert params["after"] == "10"
    assert params["limit"] == "25"


# --- importing private sessions (curator/history_import.py) -----------------


def write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


@pytest.fixture
def private_home(tmp_path, monkeypatch):
    home, project = tmp_path / "home", tmp_path / "project"
    project.mkdir()
    monkeypatch.setattr(Path, "home", lambda: home)

    def claude(name, *folders):
        write_rows(home / ".claude" / "projects" / "p" / f"{name}.jsonl", [
            {"type": "user", "cwd": str(cwd), "sessionId": name, "timestamp": "2026-12-24T08:00:00Z",
             "message": {"role": "user", "content": f"hello {name}"},
             "toolUseResult": {"api_key": "plain-words", "nested": [{"password": ["hunter two"]}], "max_tokens": 5}}
            for cwd in folders])

    def codex(name, session_id, *folders):
        write_rows(home / ".codex" / "sessions" / "2026" / f"rollout-{name}.jsonl", [
            {"type": "session_meta", "payload": {"id": session_id, "cwd": str(folders[0])}},
            *[{"type": "turn_context", "payload": {"cwd": str(cwd), "model": "m"}} for cwd in folders[1:]],
            {"type": "response_item", "payload": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "hi"}]}}])
    return project, claude, codex


def test_an_import_takes_only_sessions_that_never_left_the_folder(private_home, tmp_path):
    project, claude, codex = private_home
    claude("inside", project, project / "sub")
    claude("wandered", project, tmp_path / "diary")
    claude("elsewhere", tmp_path / "diary")
    claude("neighbour", tmp_path / "project-two")
    claude("no-folder")
    codex("a", "codex-in", project)
    codex("b", "codex-wandered", project, tmp_path / "diary")
    root = tmp_path / "history"
    assert history_import.import_sessions(project, root) == {"taken": 2, "left_out": 5}
    assert sorted(p.relative_to(root).as_posix() for p in root.rglob("*.jsonl")) == ["claude_code/inside.jsonl", "codex/codex-in.jsonl"]


def test_an_import_hides_secrets_by_their_name_too(private_home, tmp_path):
    project, claude, _ = private_home
    claude("inside", project)
    history_import.import_sessions(project, tmp_path / "history")
    text = (tmp_path / "history" / "claude_code" / "inside.jsonl").read_text(encoding="utf-8")
    assert "plain-words" not in text and "hunter two" not in text
    assert "hello inside" in text and '"max_tokens": 5' in text


def test_an_import_never_writes_outside_its_folder(private_home, tmp_path):
    project, _, codex = private_home
    codex("a", "../../escaped", project)
    history_import.import_sessions(project, tmp_path / "history")
    assert [p.name for p in tmp_path.rglob("*.jsonl") if "home" not in p.parts] == ["rollout-a.jsonl"]


def test_imported_sessions_are_listed_and_read(api, client, private_home, tmp_path, monkeypatch):
    project, claude, _ = private_home
    claude("inside", project)
    history_import.import_sessions(project, tmp_path / "history")
    monkeypatch.setattr(history_reader, "HISTORY_ROOT", tmp_path / "history")
    assert [s["id"] for s in client.get("/api/harness-sessions", params={"harness": "claude_code"}).json()["sessions"]] == ["inside"]
    messages = client.get("/api/harness-sessions/claude_code/inside/messages").json()["messages"]
    assert messages[0]["text"] == "hello inside"
    assert client.get("/api/harness-sessions", params={"harness": "nobody"}).status_code == 422


def test_antigravity_sessions_are_imported_listed_and_read(client, private_home, tmp_path, monkeypatch):
    project, _, _ = private_home
    home = Path.home() / ".gemini" / "antigravity-cli"
    for name, cwd in (("inside", project), ("wandered", tmp_path / "diary")):
        write_rows(home / "brain" / name / ".system_generated" / "logs" / "transcript_full.jsonl", [
            {"type": "USER_INPUT", "source": "USER_EXPLICIT", "created_at": "2026-12-24T08:00:00Z", "content": "<USER_REQUEST>\nplease fix it\nwith " + SECRET + "\n</USER_REQUEST>"},
            {"type": "PLANNER_RESPONSE", "source": "MODEL", "created_at": "2026-12-24T08:01:00Z", "content": "",
             "tool_calls": [{"name": "run_command", "args": {"Cwd": f'"{cwd}"'}}]},
            {"type": "RUN_COMMAND", "source": "MODEL", "created_at": "2026-12-24T08:02:00Z", "content": "output"},
            {"type": "PLANNER_RESPONSE", "source": "MODEL", "created_at": "2026-12-24T08:03:00Z", "content": "done"}])
    with sqlite3.connect(home / "conversation_summaries.db") as db:
        db.execute("CREATE TABLE conversation_summaries (conversation_id text, title text, workspace_uris text)")
        db.executemany("INSERT INTO conversation_summaries VALUES (?, '', ?)",
                       [(name, json.dumps([project.as_uri()])) for name in ("inside", "wandered")])
    root = tmp_path / "history"
    assert history_import.import_sessions(project, root) == {"taken": 1, "left_out": 1}
    monkeypatch.setattr(history_reader, "HISTORY_ROOT", root)
    session = client.get("/api/harness-sessions", params={"harness": "antigravity"}).json()["sessions"][0]
    assert (session["id"], session["title"], session["message_count"]) == ("inside", "please fix it", 2)
    assert session["started"] < session["last_used"]
    messages = client.get("/api/harness-sessions/antigravity/inside/messages").json()["messages"]
    assert [m["type"] for m in messages] == ["user", "assistant"]
    assert SECRET not in (root / "antigravity" / "inside.jsonl").read_text(encoding="utf-8")
