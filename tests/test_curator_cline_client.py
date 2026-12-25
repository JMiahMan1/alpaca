"""Real Cline harness client tests.

Hermetic: a fake `cline` executable prints recorded NDJSON event lines and
writes session files into an isolated CLINE_DATA_DIR. No real Cline, no real
provider, no network.
"""

from __future__ import annotations

import json
import os
import sqlite3
import stat
import time
from pathlib import Path

from curator.cline_client import ClineClient, cline_command
from curator.harness import detect_tool_loop

# Recorded from a real cline@3.0.77 --json run (provider/model redacted in
# assertions; the event shapes are kept intact).
GOOD_EVENTS = [
    {
        "ts": "2026-12-25T04:15:21.854Z",
        "type": "agent_event",
        "event": {
            "type": "iteration_start",
            "iteration": 1,
            "agentId": "agent_test",
            "conversationId": "conv_test",
            "parentAgentId": None,
        },
    },
    {
        "ts": "2026-12-25T04:15:22.492Z",
        "type": "agent_event",
        "event": {
            "type": "content_start",
            "contentType": "reasoning",
            "reasoning": "Working on it.",
            "redacted": False,
            "agentId": "agent_test",
            "conversationId": "conv_test",
            "parentAgentId": None,
        },
    },
    {
        "ts": "2026-12-25T04:15:30.966Z",
        "type": "agent_event",
        "event": {
            "type": "usage",
            "inputTokens": 100,
            "outputTokens": 20,
            "totalInputTokens": 100,
            "totalOutputTokens": 20,
            "totalCost": 0,
            "agentId": "agent_test",
            "conversationId": "conv_test",
            "parentAgentId": None,
        },
    },
    {
        "ts": "2026-12-25T04:15:30.969Z",
        "type": "agent_event",
        "event": {
            "type": "iteration_end",
            "iteration": 1,
            "hadToolCalls": False,
            "toolCallCount": 0,
            "agentId": "agent_test",
            "conversationId": "conv_test",
            "parentAgentId": None,
        },
    },
    {
        "ts": "2026-12-25T04:15:30.970Z",
        "type": "agent_event",
        "event": {
            "type": "done",
            "reason": "completed",
            "text": "OK - task complete",
            "iterations": 1,
            "usage": {"inputTokens": 100, "outputTokens": 20, "totalCost": 0},
            "agentId": "agent_test",
            "conversationId": "conv_test",
            "parentAgentId": None,
        },
    },
    {
        "ts": "2026-12-25T04:15:31.018Z",
        "type": "run_result",
        "finishReason": "completed",
        "iterations": 1,
        "usage": {
            "inputTokens": 100,
            "outputTokens": 20,
            "cacheReadTokens": 0,
            "cacheWriteTokens": 0,
            "totalCost": 0,
        },
        "aggregateUsage": {
            "inputTokens": 100,
            "outputTokens": 20,
            "cacheReadTokens": 0,
            "cacheWriteTokens": 0,
            "totalCost": 0,
        },
        "durationMs": 100,
        "text": "OK - task complete",
        "model": {
            "id": "test-model",
            "provider": "openrouter",
            "info": {"id": "test-model", "name": "test-model"},
        },
    },
]

PROVIDER_LIMIT_EVENT = {
    "ts": "2026-12-25T04:15:15.557Z",
    "type": "error",
    "message": "Rate limit exceeded: free-models-per-day-high-balance.",
}


def _write_fake_cline(path: Path) -> Path:
    script = path / "cline"
    script.write_text(
        """#!/usr/bin/env python3
import json, os, sys, time
argv = sys.argv[1:]
argv_file = os.environ.get('CLINE_TEST_ARGV_FILE')
if argv_file:
    with open(argv_file, 'w', encoding='utf-8') as fh:
        json.dump(argv, fh)
# consume stdin so the caller can close it
try:
    sys.stdin.read()
except Exception:
    pass
behavior = os.environ.get('CLINE_TEST_BEHAVIOR', 'good')
data_dir = os.environ.get('CLINE_DATA_DIR', '')
session_id = os.environ.get('CLINE_TEST_SESSION_ID', 'sess_test_1')
# find --id if passed (resume)
for i, a in enumerate(argv):
    if a == '--id' and i + 1 < len(argv):
        session_id = argv[i + 1]
def emit(obj):
    print(json.dumps(obj), flush=True)
def write_session(status='completed', exit_code=0, text='OK - task complete'):
    if not data_dir:
        return
    sess_dir = os.path.join(data_dir, 'sessions', session_id)
    os.makedirs(sess_dir, exist_ok=True)
    db_dir = os.path.join(data_dir, 'db')
    os.makedirs(db_dir, exist_ok=True)
    db = os.path.join(db_dir, 'sessions.db')
    conn = __import__('sqlite3').connect(db)
    conn.execute(\"\"\"CREATE TABLE IF NOT EXISTS sessions (
        session_id TEXT PRIMARY KEY, source TEXT, pid INTEGER, started_at TEXT, ended_at TEXT,
        exit_code INTEGER, status TEXT, status_lock INTEGER, interactive INTEGER, provider TEXT,
        model TEXT, cwd TEXT, workspace_root TEXT, team_name TEXT, enable_tools INTEGER,
        enable_spawn INTEGER, enable_teams INTEGER, parent_session_id TEXT, parent_agent_id TEXT,
        agent_id TEXT, conversation_id TEXT, is_subagent INTEGER DEFAULT 0, prompt TEXT,
        metadata_json TEXT, transcript_path TEXT DEFAULT '', hook_path TEXT DEFAULT '',
        messages_path TEXT DEFAULT '', updated_at TEXT)\"\"\")
    messages_path = os.path.join(sess_dir, session_id + '.messages.json')
    messages = {
        'version': 1,
        'updated_at': '2026-12-25T04:15:31.018Z',
        'agent': {},
        'sessionId': session_id,
        'origin': 'cli',
        'messages': [
            {'id': 'u1', 'role': 'user', 'content': [{'type': 'text', 'text': 'do the thing'}]},
            {'id': 'a1', 'role': 'assistant', 'content': [
                {'type': 'thinking', 'thinking': 'Working on it.'},
                {'type': 'tool_use', 'id': 't1', 'name': 'submit_and_exit', 'input': {'summary': text, 'verified': True}}
            ], 'modelInfo': {'id': 'test-model', 'provider': 'openrouter'}, 'metrics': {'inputTokens': 100, 'outputTokens': 20, 'cacheReadTokens': 0, 'cacheWriteTokens': 0}},
            {'id': 'u2', 'role': 'user', 'content': [{'type': 'tool_result', 'tool_use_id': 't1', 'name': 'submit_and_exit', 'content': text}]}
        ],
        'system_prompt': ''
    }
    with open(messages_path, 'w', encoding='utf-8') as fh:
        json.dump(messages, fh)
    meta = json.dumps({'title': 'Do the thing', 'usage': {'inputTokens': 100, 'outputTokens': 20, 'cacheReadTokens': 0, 'cacheWriteTokens': 0, 'totalCost': 0}, 'aggregateUsage': {'inputTokens': 100, 'outputTokens': 20, 'cacheReadTokens': 0, 'cacheWriteTokens': 0, 'totalCost': 0}})
    conn.execute(\"\"\"INSERT OR REPLACE INTO sessions
        (session_id, source, pid, started_at, ended_at, exit_code, status, provider, model, cwd, workspace_root, prompt, metadata_json, messages_path, updated_at)
        VALUES (?, 'cli', ?, '2026-12-25T04:15:21.782Z', '2026-12-25T04:15:31.016Z', ?, ?, 'openrouter', 'test-model', ?, ?, 'do the thing', ?, ?, '2026-12-25T04:15:31.018Z')\"\"\",
        (session_id, os.getpid(), exit_code, status, os.getcwd(), os.getcwd(), meta, messages_path))
    conn.commit()
    conn.close()
    session_json = os.path.join(sess_dir, session_id + '.json')
    with open(session_json, 'w', encoding='utf-8') as fh:
        json.dump({'version': 1, 'session_id': session_id, 'cwd': os.getcwd(), 'messages_path': messages_path, 'metadata': {'title': 'Do the thing', 'usage': {'inputTokens': 100, 'outputTokens': 20, 'cacheReadTokens': 0, 'cacheWriteTokens': 0}}}, fh)

if behavior == 'good':
    write_session(status='completed', exit_code=0)
    for line in json.loads(os.environ.get('CLINE_TEST_EVENTS', '[]')):
        emit(line)
    raise SystemExit(0)
if behavior == 'resume':
    write_session(status='completed', exit_code=0)
    for line in json.loads(os.environ.get('CLINE_TEST_EVENTS', '[]')):
        emit(line)
    raise SystemExit(0)
if behavior == 'provider_limit':
    emit(json.loads(os.environ.get('CLINE_TEST_ERROR_EVENT', '{}')))
    raise SystemExit(1)
if behavior == 'crash':
    emit({'ts': '2026-12-25T04:15:21.854Z', 'type': 'agent_event', 'event': {'type': 'iteration_start', 'iteration': 1}})
    sys.stdout.flush()
    raise SystemExit(2)
if behavior == 'hang':
    emit({'ts': '2026-12-25T04:15:21.854Z', 'type': 'agent_event', 'event': {'type': 'iteration_start', 'iteration': 1}})
    sys.stdout.flush()
    while True:
        time.sleep(1)
raise SystemExit(3)
""",
        encoding="utf-8",
    )
    script.chmod(script.stat().st_mode | stat.S_IEXEC)
    return script


def _setup_fake(monkeypatch, tmp_path: Path, behavior: str, *, session_id: str = "sess_test_1") -> Path:
    fake = _write_fake_cline(tmp_path)
    data_dir = tmp_path / "cline-data"
    data_dir.mkdir(exist_ok=True)
    monkeypatch.setenv("CLINE_BIN", str(fake))
    monkeypatch.setenv("CLINE_DATA_DIR", str(data_dir))
    monkeypatch.setenv("CLINE_TEST_BEHAVIOR", behavior)
    monkeypatch.setenv("CLINE_TEST_SESSION_ID", session_id)
    monkeypatch.setenv("CLINE_TEST_EVENTS", json.dumps(GOOD_EVENTS))
    monkeypatch.setenv("CLINE_TEST_ERROR_EVENT", json.dumps(PROVIDER_LIMIT_EVENT))
    argv_file = tmp_path / "argv.json"
    monkeypatch.setenv("CLINE_TEST_ARGV_FILE", str(argv_file))
    return argv_file


def test_cline_command_builds_headless_json_resume():
    argv = cline_command(
        model="openrouter/deepseek/deepseek-chat-v3.1:free",
        session_id="sess_123",
        cwd="/tmp/work",
        timeout_s=120,
        json_output=True,
    )
    assert argv[:2] == ["cline", "--json"]
    assert "--id" in argv
    assert "sess_123" in argv
    assert "-c" in argv
    assert "/tmp/work" in argv
    assert "-t" in argv
    assert "120" in argv
    assert "-P" in argv
    assert "openrouter" in argv
    assert "-m" in argv
    assert "deepseek/deepseek-chat-v3.1:free" in argv
    assert "--key" not in argv
    assert "-k" not in argv


def test_good_run_writes_log_and_records_events(monkeypatch, tmp_path):
    argv_file = _setup_fake(monkeypatch, tmp_path, "good")
    client = ClineClient()
    log = tmp_path / "run.log"
    handle = client.run(
        "openrouter/test-model",
        "Reply with exactly the word OK and nothing else.",
        cwd=str(tmp_path),
        log_path=log,
    )
    # wait for exit
    for _ in range(100):
        if handle.proc.poll() is not None:
            break
        time.sleep(0.05)
    assert handle.proc.wait(timeout=5) == 0
    text = log.read_text(encoding="utf-8")
    # recorded event lines present
    assert '"type": "agent_event"' in text
    assert '"type": "run_result"' in text
    assert '"finishReason": "completed"' in text
    argv = json.loads(argv_file.read_text(encoding="utf-8"))
    assert "--json" in argv
    assert "-P" in argv
    assert "openrouter" in argv
    assert "-m" in argv
    assert "test-model" in argv
    assert "--key" not in argv


def test_resume_passes_session_id(monkeypatch, tmp_path):
    argv_file = _setup_fake(monkeypatch, tmp_path, "resume", session_id="sess_resume_1")
    client = ClineClient()
    log = tmp_path / "run.log"
    handle = client.run(
        "openrouter/test-model",
        "continue",
        cwd=str(tmp_path),
        log_path=log,
        session_id="sess_resume_1",
    )
    handle.proc.wait(timeout=5)
    argv = json.loads(argv_file.read_text(encoding="utf-8"))
    assert "--id" in argv
    idx = argv.index("--id")
    assert argv[idx + 1] == "sess_resume_1"


def test_run_without_log_path_returns_usable_handle(monkeypatch, tmp_path):
    _setup_fake(monkeypatch, tmp_path, "good", session_id="sess_nolog_1")
    client = ClineClient()
    handle = client.run(
        "openrouter/test-model",
        "hello",
        cwd=str(tmp_path),
        session_id="sess_nolog_1",
    )
    assert handle is not None
    assert handle.proc is not None
    handle.proc.wait(timeout=5)
    assert handle.proc.poll() is not None


def test_provider_limit_error_is_visible_in_log(monkeypatch, tmp_path):
    _setup_fake(monkeypatch, tmp_path, "provider_limit")
    client = ClineClient()
    log = tmp_path / "run.log"
    handle = client.run(
        "openrouter/test-model",
        "hello",
        cwd=str(tmp_path),
        log_path=log,
    )
    code = handle.proc.wait(timeout=5)
    assert code != 0
    text = log.read_text(encoding="utf-8")
    assert "Rate limit exceeded" in text
    assert '"type": "error"' in text


def test_crash_exits_nonzero_and_keeps_partial_output(monkeypatch, tmp_path):
    _setup_fake(monkeypatch, tmp_path, "crash")
    client = ClineClient()
    log = tmp_path / "run.log"
    handle = client.run(
        "openrouter/test-model",
        "hello",
        cwd=str(tmp_path),
        log_path=log,
    )
    code = handle.proc.wait(timeout=5)
    assert code == 2
    text = log.read_text(encoding="utf-8")
    assert '"iteration_start"' in text


def test_stop_terminates_hanging_run(monkeypatch, tmp_path):
    _setup_fake(monkeypatch, tmp_path, "hang")
    client = ClineClient()
    log = tmp_path / "run.log"
    handle = client.run(
        "openrouter/test-model",
        "hello",
        cwd=str(tmp_path),
        log_path=log,
    )
    # process should be running
    time.sleep(0.2)
    assert handle.proc.poll() is None
    handle.terminate(grace_s=0.2)
    assert handle.proc.poll() is not None


def test_interrupt_session_ends_the_real_sleeping_child(monkeypatch, tmp_path):
    _setup_fake(monkeypatch, tmp_path, "hang", session_id="sess_stop_1")
    client = ClineClient()
    log = tmp_path / "run.log"
    handle = client.run(
        "openrouter/test-model",
        "hello",
        cwd=str(tmp_path),
        log_path=log,
        session_id="sess_stop_1",
    )
    time.sleep(0.2)
    assert handle.proc.poll() is None  # a real sleeping child is alive
    assert client.interrupt_session("sess_stop_1", cwd=str(tmp_path)) is True
    # The signal really reached the child.
    assert handle.proc.wait(timeout=5) is not None
    assert handle.proc.poll() is not None


def test_interrupt_session_false_for_unknown_session(monkeypatch, tmp_path):
    _setup_fake(monkeypatch, tmp_path, "good")
    client = ClineClient()
    # This client never started a process for that session id.
    assert client.interrupt_session("no_such_session", cwd=str(tmp_path)) is False


def test_interrupt_session_false_after_exit(monkeypatch, tmp_path):
    _setup_fake(monkeypatch, tmp_path, "good", session_id="sess_done_1")
    client = ClineClient()
    log = tmp_path / "run.log"
    handle = client.run(
        "openrouter/test-model",
        "hello",
        cwd=str(tmp_path),
        log_path=log,
        session_id="sess_done_1",
    )
    handle.proc.wait(timeout=5)
    # The run already exited: nothing to signal, no false success.
    assert client.interrupt_session("sess_done_1", cwd=str(tmp_path)) is False


def test_session_history_messages_and_tokens(monkeypatch, tmp_path):
    _setup_fake(monkeypatch, tmp_path, "good", session_id="sess_hist_1")
    client = ClineClient()
    log = tmp_path / "run.log"
    handle = client.run("openrouter/test-model", "do the thing", cwd=str(tmp_path), log_path=log)
    handle.proc.wait(timeout=5)

    sessions = client.list_sessions()
    assert any(s.get("id") == "sess_hist_1" for s in sessions)

    detail = client.session_detail("sess_hist_1")
    assert detail is not None
    assert detail.get("id") == "sess_hist_1"
    assert detail.get("directory") == str(tmp_path)

    last = client.last_message("sess_hist_1")
    assert isinstance(last, dict)
    assert last.get("role") == "assistant"
    text_parts = [p for p in last.get("parts", []) if p.get("type") == "text"]
    assert text_parts
    assert "OK - task complete" in text_parts[0].get("text", "") or "Working on it" in text_parts[0].get("text", "")

    recent = client.recent_messages("sess_hist_1", limit=10)
    assert len(recent) >= 2
    assert any(m.get("role") == "assistant" for m in recent)
    assert any(m.get("role") == "user" for m in recent)
    # assistant message has reasoning and tool parts (converted)
    assistant = [m for m in recent if m.get("role") == "assistant"][-1]
    kinds = {p.get("type") for p in assistant.get("parts", []) if isinstance(p, dict)}
    assert "reasoning" in kinds
    assert "tool" in kinds

    tokens = client.session_tokens("sess_hist_1")
    assert isinstance(tokens, int)
    assert tokens > 0
    # no made-up reasoning count

    all_msgs = client.all_messages("sess_hist_1")
    assert len(all_msgs) >= len(recent)


def test_sessions_in_worktree_filters(monkeypatch, tmp_path):
    _setup_fake(monkeypatch, tmp_path, "good", session_id="sess_wt_1")
    client = ClineClient()
    log = tmp_path / "run.log"
    handle = client.run("openrouter/test-model", "do the thing", cwd=str(tmp_path), log_path=log)
    handle.proc.wait(timeout=5)

    in_wt = client.sessions_in_worktree(str(tmp_path))
    assert any(s.get("id") == "sess_wt_1" for s in in_wt)
    other = client.sessions_in_worktree(str(tmp_path / "nope"))
    assert other == []


def test_unknown_session_returns_none_not_zero(monkeypatch, tmp_path):
    _setup_fake(monkeypatch, tmp_path, "good")
    client = ClineClient()
    assert client.last_message("no_such_session") is None
    assert client.recent_messages("no_such_session") == []
    assert client.all_messages("no_such_session") == []
    assert client.session_tokens("no_such_session") is None
    detail = client.session_detail("no_such_session")
    assert detail is None


def test_compacted_copy_is_empty(monkeypatch, tmp_path):
    _setup_fake(monkeypatch, tmp_path, "good")
    client = ClineClient()
    assert client.compacted_copy("any") == ""


def test_tool_loop_detection_on_converted_messages(monkeypatch, tmp_path):
    _setup_fake(monkeypatch, tmp_path, "good", session_id="sess_loop_1")
    # build a messages file with a repeated tool call
    data_dir = Path(os.environ["CLINE_DATA_DIR"])
    sess_dir = data_dir / "sessions" / "sess_loop_1"
    sess_dir.mkdir(parents=True, exist_ok=True)
    db_dir = data_dir / "db"
    db_dir.mkdir(parents=True, exist_ok=True)
    messages = {
        "version": 1, "updated_at": "2026-12-25T04:15:31.018Z", "agent": {}, "sessionId": "sess_loop_1", "origin": "cli",
        "messages": [
            {"id": "u1", "role": "user", "content": [{"type": "text", "text": "go"}]},
        ] + [
            {"id": f"a{i}", "role": "assistant", "content": [
                {"type": "tool_use", "id": f"t{i}", "name": "read_file", "input": {"path": "same.txt"}}
            ]} for i in range(6)
        ] + [
            {"id": f"u{i+2}", "role": "user", "content": [
                {"type": "tool_result", "tool_use_id": f"t{i}", "name": "read_file", "content": "same"}
            ]} for i in range(6)
        ],
        "system_prompt": ""
    }
    (sess_dir / "sess_loop_1.messages.json").write_text(json.dumps(messages), encoding="utf-8")
    con = sqlite3.connect(str(db_dir / "sessions.db"))
    con.execute("""CREATE TABLE IF NOT EXISTS sessions (
        session_id TEXT PRIMARY KEY, source TEXT, pid INTEGER, started_at TEXT, ended_at TEXT,
        exit_code INTEGER, status TEXT, status_lock INTEGER, interactive INTEGER, provider TEXT,
        model TEXT, cwd TEXT, workspace_root TEXT, team_name TEXT, enable_tools INTEGER,
        enable_spawn INTEGER, enable_teams INTEGER, parent_session_id TEXT, parent_agent_id TEXT,
        agent_id TEXT, conversation_id TEXT, is_subagent INTEGER DEFAULT 0, prompt TEXT,
        metadata_json TEXT, transcript_path TEXT DEFAULT '', hook_path TEXT DEFAULT '',
        messages_path TEXT DEFAULT '', updated_at TEXT)""")
    con.execute("INSERT OR REPLACE INTO sessions (session_id,cwd,workspace_root,messages_path,metadata_json,updated_at,started_at,ended_at,status) VALUES (?,?,?,?,?,?,?,?,?)",
        ("sess_loop_1", str(tmp_path), str(tmp_path), str(sess_dir / "sess_loop_1.messages.json"), "{}", "2026-12-25T04:15:31.018Z", "2026-12-25T04:15:21.782Z", "2026-12-25T04:15:31.016Z", "completed"))
    con.commit()
    con.close()
    client = ClineClient()
    msgs = client.all_messages("sess_loop_1")
    loop = detect_tool_loop(msgs)
    # The repeated read_file call with the same input must be flagged.
    assert loop is not None
    assert loop[1] == 6
    assert "read_file" in loop[0] or "same.txt" in loop[0]
