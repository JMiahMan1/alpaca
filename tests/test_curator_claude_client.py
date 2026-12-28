"""ClaudeCodeClient: command construction, run/probe, session files.

Hermetic by construction: a fake ``claude`` executable refuses unknown
options with exit 2 (like the real CLI), records its argv, prints recorded
NDJSON event lines, and writes session files into an isolated
CLAUDE_SESSIONS_DIR. No real Claude Code, no real provider, no network.
"""

from __future__ import annotations

import json
import os
import stat
import time
from pathlib import Path

from curator.claude_client import (
    DEFAULT_AUTH_FILE,
    DEFAULT_SESSIONS_DIR,
    ClaudeCodeClient,
    claude_command,
)

GOOD_EVENTS = [
    {"type": "system", "subtype": "init", "session_id": "sess_test_1", "cwd": "/tmp/x", "model": "claude-sonnet", "created": 1766700000000},
    {"type": "assistant", "message": {"role": "assistant", "content": [{"type": "text", "text": "OK - task complete"}]}, "model": "claude-sonnet"},
    {"type": "usage", "usage": {"inputTokens": 100, "outputTokens": 20}},
    {"type": "result", "subtype": "success", "text": "OK - task complete", "finish_reason": "completed"},
]

PROVIDER_LIMIT_EVENT = {
    "type": "error",
    "message": "Rate limit exceeded: free-models-per-day-high-balance.",
}

FAKE_CLAUDE = r'''#!/usr/bin/env python3
import json, os, sys, time
argv = sys.argv[1:]
argv_file = os.environ.get('CLAUDE_TEST_ARGV_FILE')
if argv_file:
    with open(argv_file, 'w', encoding='utf-8') as fh:
        json.dump(argv, fh)

# Refuse unknown options with exit 2, like the real CLI.
VALID_SHORT = {'-p'}
VALID_LONG = {'--output-format', '--verbose', '--permission-mode', '--model', '--resume'}
VALUE_OPTIONS = {'--output-format', '--permission-mode', '--model', '--resume'}
i = 0
while i < len(argv):
    a = argv[i]
    if a.startswith('--') and a not in VALID_LONG:
        print('Error: unexpected argument: ' + a, file=sys.stderr)
        raise SystemExit(2)
    if a.startswith('-') and not a.startswith('--') and a not in VALID_SHORT:
        print('Error: unexpected argument: ' + a, file=sys.stderr)
        raise SystemExit(2)
    if a in VALUE_OPTIONS:
        if i + 1 >= len(argv):
            print('Error: option ' + a + ' requires a value', file=sys.stderr)
            raise SystemExit(2)
        i += 2
        continue
    i += 1

# consume stdin so the caller can close it
try:
    sys.stdin.read()
except Exception:
    pass

# session id: from --resume if present
session_id = os.environ.get('CLAUDE_TEST_SESSION_ID', 'sess_test_1')
for i, a in enumerate(argv):
    if a == '--resume' and i + 1 < len(argv):
        session_id = argv[i + 1]

# write session file under <projects>/<folder with / as ->/<id>.jsonl
sessions_root = os.environ.get('CLAUDE_SESSIONS_DIR', '')
cwd = os.environ.get('CLAUDE_TEST_CWD', os.getcwd())
project_folder = cwd.replace('/', '-')
if sessions_root:
    proj_dir = os.path.join(sessions_root, project_folder)
    os.makedirs(proj_dir, exist_ok=True)
    lines = [
        {'type': 'system', 'subtype': 'init', 'id': session_id, 'cwd': cwd, 'model': 'claude-sonnet', 'created': 1766700000000},
        {'type': 'assistant', 'message': {'role': 'assistant', 'content': [{'type': 'text', 'text': 'OK - task complete'}]}, 'model': 'claude-sonnet'},
        {'type': 'usage', 'usage': {'inputTokens': 100, 'outputTokens': 20}},
    ]
    with open(os.path.join(proj_dir, session_id + '.jsonl'), 'w', encoding='utf-8') as fh:
        for line in lines:
            fh.write(json.dumps(line) + '\n')

def emit(obj):
    print(json.dumps(obj), flush=True)

behavior = os.environ.get('CLAUDE_TEST_BEHAVIOR', 'good')
if behavior == 'good':
    for line in json.loads(os.environ.get('CLAUDE_TEST_EVENTS', '[]')):
        emit(line)
    raise SystemExit(0)
if behavior == 'resume':
    for line in json.loads(os.environ.get('CLAUDE_TEST_EVENTS', '[]')):
        emit(line)
    raise SystemExit(0)
if behavior == 'provider_limit':
    emit(json.loads(os.environ.get('CLAUDE_TEST_ERROR_EVENT', '{}')))
    raise SystemExit(1)
if behavior == 'crash':
    emit({'type': 'system', 'subtype': 'init', 'id': 'sess_crash_1', 'cwd': '/tmp/x', 'model': 'claude-sonnet', 'created': 1766700000000})
    sys.stdout.flush()
    raise SystemExit(2)
if behavior == 'hang':
    emit({'type': 'system', 'subtype': 'init', 'id': 'sess_hang_1', 'cwd': '/tmp/x', 'model': 'claude-sonnet', 'created': 1766700000000})
    sys.stdout.flush()
    while True:
        time.sleep(1)
raise SystemExit(3)
'''


def _write_fake_claude(path: Path) -> Path:
    script = path / "claude"
    script.write_text(FAKE_CLAUDE, encoding="utf-8")
    script.chmod(script.stat().st_mode | stat.S_IEXEC)
    return script


def _setup_fake(monkeypatch, tmp_path: Path, behavior: str, *, session_id: str = "sess_test_1") -> Path:
    fake = _write_fake_claude(tmp_path)
    sessions_root = tmp_path / "claude-projects"
    sessions_root.mkdir(exist_ok=True)
    home = tmp_path / "home"
    (home / ".claude").mkdir(parents=True, exist_ok=True)
    (home / ".claude" / ".credentials.json").write_text("{}", encoding="utf-8")
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("CLAUDE_BIN", str(fake))
    monkeypatch.setenv("CLAUDE_SESSIONS_DIR", str(sessions_root))
    monkeypatch.setenv("CLAUDE_TEST_BEHAVIOR", behavior)
    monkeypatch.setenv("CLAUDE_TEST_SESSION_ID", session_id)
    monkeypatch.setenv("CLAUDE_TEST_CWD", str(tmp_path))
    monkeypatch.setenv("CLAUDE_TEST_EVENTS", json.dumps(GOOD_EVENTS))
    monkeypatch.setenv("CLAUDE_TEST_ERROR_EVENT", json.dumps(PROVIDER_LIMIT_EVENT))
    argv_file = tmp_path / "argv.json"
    monkeypatch.setenv("CLAUDE_TEST_ARGV_FILE", str(argv_file))
    return argv_file


def test_claude_command_includes_verified_flags():
    argv = claude_command()
    assert argv[0] == "claude"
    assert "-p" in argv
    assert "--output-format" in argv
    assert "stream-json" in argv
    assert "--verbose" in argv
    assert "--permission-mode" in argv
    assert "acceptEdits" in argv
    assert "--stream-json" not in argv
    assert "--timeout" not in argv
    assert "--resume" not in argv
    assert "--model" not in argv


def test_claude_command_resume_passes_session_id():
    argv = claude_command(session_id="sess_resume_1")
    assert "--resume" in argv
    idx = argv.index("--resume")
    assert argv[idx + 1] == "sess_resume_1"


def test_claude_command_model_and_no_timeout():
    argv = claude_command(model="claude-sonnet-4")
    assert "--model" in argv
    idx = argv.index("--model")
    assert argv[idx + 1] == "claude-sonnet-4"
    assert "--timeout" not in argv


def test_good_run_writes_log_and_records_events(monkeypatch, tmp_path):
    argv_file = _setup_fake(monkeypatch, tmp_path, "good")
    client = ClaudeCodeClient()
    log = tmp_path / "run.log"
    handle = client.run(
        "claude-sonnet-4",
        "Reply with exactly the word OK and nothing else.",
        cwd=str(tmp_path),
        log_path=log,
    )
    for _ in range(100):
        if handle.proc.poll() is not None:
            break
        time.sleep(0.05)
    assert handle.proc.wait(timeout=5) == 0
    text = log.read_text(encoding="utf-8")
    assert '"type": "system"' in text
    assert '"type": "assistant"' in text
    assert '"type": "usage"' in text
    assert '"finish_reason": "completed"' in text
    argv = json.loads(argv_file.read_text(encoding="utf-8"))
    assert "-p" in argv
    assert "--output-format" in argv
    assert "--stream-json" not in argv
    assert "--key" not in argv


def test_resume_passes_session_id(monkeypatch, tmp_path):
    argv_file = _setup_fake(monkeypatch, tmp_path, "resume", session_id="sess_resume_1")
    client = ClaudeCodeClient()
    log = tmp_path / "run.log"
    handle = client.run(
        "claude-sonnet-4",
        "continue",
        cwd=str(tmp_path),
        log_path=log,
        session_id="sess_resume_1",
    )
    handle.proc.wait(timeout=5)
    argv = json.loads(argv_file.read_text(encoding="utf-8"))
    assert "--resume" in argv
    idx = argv.index("--resume")
    assert argv[idx + 1] == "sess_resume_1"


def test_run_without_log_path_returns_usable_handle(monkeypatch, tmp_path):
    _setup_fake(monkeypatch, tmp_path, "good", session_id="sess_nolog_1")
    client = ClaudeCodeClient()
    handle = client.run(
        "claude-sonnet-4",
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
    client = ClaudeCodeClient()
    log = tmp_path / "run.log"
    handle = client.run(
        "claude-sonnet-4",
        "hello",
        cwd=str(tmp_path),
        log_path=log,
    )
    code = handle.proc.wait(timeout=5)
    assert code != 0
    text = log.read_text(encoding="utf-8")
    assert "Rate limit exceeded" in text


def test_crash_exits_nonzero_and_keeps_partial_output(monkeypatch, tmp_path):
    _setup_fake(monkeypatch, tmp_path, "crash")
    client = ClaudeCodeClient()
    log = tmp_path / "run.log"
    handle = client.run(
        "claude-sonnet-4",
        "hello",
        cwd=str(tmp_path),
        log_path=log,
    )
    code = handle.proc.wait(timeout=5)
    assert code == 2
    text = log.read_text(encoding="utf-8")
    assert '"type": "system"' in text


def test_stop_terminates_hanging_run(monkeypatch, tmp_path):
    _setup_fake(monkeypatch, tmp_path, "hang")
    client = ClaudeCodeClient()
    log = tmp_path / "run.log"
    handle = client.run(
        "claude-sonnet-4",
        "hello",
        cwd=str(tmp_path),
        log_path=log,
    )
    time.sleep(0.2)
    assert handle.proc.poll() is None
    handle.terminate(grace_s=0.2)
    assert handle.proc.poll() is not None


def test_interrupt_session_ends_the_real_sleeping_child(monkeypatch, tmp_path):
    _setup_fake(monkeypatch, tmp_path, "hang", session_id="sess_stop_1")
    client = ClaudeCodeClient()
    log = tmp_path / "run.log"
    handle = client.run(
        "claude-sonnet-4",
        "hello",
        cwd=str(tmp_path),
        log_path=log,
        session_id="sess_stop_1",
    )
    time.sleep(0.2)
    assert handle.proc.poll() is None
    assert client.interrupt_session("sess_stop_1", cwd=str(tmp_path)) is True
    assert handle.proc.poll() is not None


def test_probe_says_not_installed_when_binary_missing(monkeypatch, tmp_path):
    _setup_fake(monkeypatch, tmp_path, "good")
    monkeypatch.setenv("CLAUDE_BIN", str(tmp_path / "missing" / "claude"))
    client = ClaudeCodeClient()
    result = client.probe(
        "claude-sonnet-4",
        "probe prompt",
        cwd=str(tmp_path),
        timeout=20.0,
    )
    assert result.returncode == 1
    assert result.stderr == "not installed"
    assert not (tmp_path / "argv.json").exists()


def test_probe_says_not_signed_in_when_auth_missing(monkeypatch, tmp_path):
    _setup_fake(monkeypatch, tmp_path, "good")
    home = tmp_path / "signed-out"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    client = ClaudeCodeClient()
    result = client.probe(
        "claude-sonnet-4",
        "probe prompt",
        cwd=str(tmp_path),
        timeout=20.0,
    )
    assert result.returncode == 1
    assert result.stderr == "not signed in"
    assert not (tmp_path / "argv.json").exists()


def test_run_raises_not_installed_instead_of_spawning(monkeypatch, tmp_path):
    _setup_fake(monkeypatch, tmp_path, "good")
    monkeypatch.setenv("CLAUDE_BIN", str(tmp_path / "missing" / "claude"))
    client = ClaudeCodeClient()
    try:
        client.run("claude-sonnet-4", "hello", cwd=str(tmp_path))
    except RuntimeError as exc:
        assert str(exc) == "not installed"
    else:
        raise AssertionError("run() should refuse when the CLI is missing")


def test_run_raises_not_signed_in_instead_of_spawning(monkeypatch, tmp_path):
    _setup_fake(monkeypatch, tmp_path, "good")
    home = tmp_path / "signed-out"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    client = ClaudeCodeClient()
    try:
        client.run("claude-sonnet-4", "hello", cwd=str(tmp_path))
    except RuntimeError as exc:
        assert str(exc) == "not signed in"
    else:
        raise AssertionError("run() should refuse when the CLI is signed out")


def test_probe_returns_recorded_output(monkeypatch, tmp_path):
    argv_file = _setup_fake(monkeypatch, tmp_path, "good")
    client = ClaudeCodeClient()
    result = client.probe(
        "claude-sonnet-4",
        "probe prompt",
        cwd=str(tmp_path),
        timeout=20.0,
    )
    assert result.returncode == 0
    assert '"type": "system"' in result.stdout
    argv = json.loads(argv_file.read_text(encoding="utf-8"))
    assert "-p" in argv
    assert "--stream-json" not in argv


def test_list_sessions_reads_jsonl_files(monkeypatch, tmp_path):
    _setup_fake(monkeypatch, tmp_path, "good")
    client = ClaudeCodeClient()
    handle = client.run("claude-sonnet-4", "hello", cwd=str(tmp_path))
    handle.proc.wait(timeout=5)
    sessions = client.list_sessions(cwd=str(tmp_path))
    assert len(sessions) >= 1
    ids = [s["id"] for s in sessions]
    assert "sess_test_1" in ids


def test_session_detail_returns_messages_and_tokens(monkeypatch, tmp_path):
    _setup_fake(monkeypatch, tmp_path, "good")
    client = ClaudeCodeClient()
    handle = client.run("claude-sonnet-4", "hello", cwd=str(tmp_path))
    handle.proc.wait(timeout=5)
    detail = client.session_detail("sess_test_1", cwd=str(tmp_path))
    assert detail is not None
    assert detail["id"] == "sess_test_1"
    assert detail["tokens"] is not None
    assert detail["tokens"]["input"] == 100
    assert detail["tokens"]["output"] == 20
    assert any(p["type"] == "text" and "task complete" in p["text"] for p in detail["messages"])


def test_claude_session_summary_reads_real_format(monkeypatch, tmp_path):
    """Assert list_sessions and session_detail work with the repo's recorded session format.
    See tests/test_curator_harness_history.py::test_read_harness_messages_claude_code_feeds_message_text.
    """
    # Set up CLAUDE_SESSIONS_DIR so list_sessions reads from our test dir
    sessions_dir = tmp_path / "claude-projects"
    sessions_dir.mkdir(parents=True)
    monkeypatch.setenv("CLAUDE_SESSIONS_DIR", str(sessions_dir))

    rows = [
        {"type": "user", "sessionId": "claude-sess-1", "timestamp": "2026-12-01T10:00:00Z", "cwd": str(tmp_path), "isSidechain": False,
         "message": {"role": "user", "content": "do thing"}},
        {"type": "assistant", "sessionId": "claude-sess-1", "timestamp": "2026-12-01T10:05:00Z", "cwd": str(tmp_path), "isSidechain": False,
         "message": {"role": "assistant", "model": "claude-sonnet-4", "content": [{"type": "text", "text": "done"}]}},
        {"type": "summary", "summary": "noise that must not leak"},
    ]
    # Claude sessions live at <projects>/<cwd-with-slashes-as-dashes>/<id>.jsonl
    project_folder = str(tmp_path).replace("/", "-")
    session_file = sessions_dir / project_folder / "claude-sess-1.jsonl"
    session_file.parent.mkdir(parents=True, exist_ok=True)
    session_file.write_text(
        "\n".join(json.dumps(row) for row in rows), encoding="utf-8"
    )
    client = ClaudeCodeClient()
    sessions = client.list_sessions(cwd=str(tmp_path))
    assert len(sessions) == 1
    session = sessions[0]
    assert session["id"] == "claude-sess-1"
    # list_sessions stores canonical (realpath) directories.
    assert session["directory"] == os.path.realpath(str(tmp_path))
    assert session["model"] == "claude-sonnet-4"
    detail = client.session_detail("claude-sess-1", cwd=str(tmp_path))
    assert detail is not None
    assert detail["id"] == "claude-sess-1"
    messages = detail.get("messages", [])
    assert any(p.get("type") == "text" and "do thing" in p.get("text", "") for p in messages)
    assert any(p.get("type") == "text" and "done" in p.get("text", "") for p in messages)
    # summary rows are not surfaced as messages, so noise must not leak
    for p in messages:
        assert "noise" not in p.get("text", "")


def test_claude_session_ignores_sidechain_rows(monkeypatch, tmp_path):
    """Sidechain rows must not leak into session messages or model metadata."""
    sessions_dir = tmp_path / "claude-projects"
    sessions_dir.mkdir(parents=True)
    monkeypatch.setenv("CLAUDE_SESSIONS_DIR", str(sessions_dir))
    rows = [
        {"type": "user", "sessionId": "claude-side-1", "timestamp": "2026-12-01T10:00:00Z", "cwd": str(tmp_path), "isSidechain": False,
         "message": {"role": "user", "content": "real question"}},
        {"type": "assistant", "sessionId": "claude-side-1", "timestamp": "2026-12-01T10:05:00Z", "cwd": str(tmp_path), "isSidechain": True,
         "message": {"role": "assistant", "model": "sidechain-model", "content": [{"type": "text", "text": "sidechain noise"}]}},
        {"type": "assistant", "sessionId": "claude-side-1", "timestamp": "2026-12-01T10:06:00Z", "cwd": str(tmp_path), "isSidechain": False,
         "message": {"role": "assistant", "model": "claude-sonnet-4", "content": [{"type": "text", "text": "real answer"}]}},
    ]
    project_folder = str(tmp_path).replace("/", "-")
    session_file = sessions_dir / project_folder / "claude-side-1.jsonl"
    session_file.parent.mkdir(parents=True, exist_ok=True)
    session_file.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")
    client = ClaudeCodeClient()
    detail = client.session_detail("claude-side-1", cwd=str(tmp_path))
    assert detail is not None
    messages = detail.get("messages", [])
    assert any("real question" in p.get("text", "") for p in messages)
    assert any("real answer" in p.get("text", "") for p in messages)
    assert not any("sidechain noise" in p.get("text", "") for p in messages)
    # model should come from non-sidechain row
    sessions = client.list_sessions(cwd=str(tmp_path))
    assert sessions[0]["model"] == "claude-sonnet-4"


def test_claude_all_messages_reads_recorded_format(monkeypatch, tmp_path):
    """all_messages/recent_messages surface real question/answer rows with correct roles from a recorded session file."""
    sessions_dir = tmp_path / "claude-projects"
    sessions_dir.mkdir(parents=True)
    monkeypatch.setenv("CLAUDE_SESSIONS_DIR", str(sessions_dir))
    rows = [
        {"type": "assistant", "sessionId": "claude-msg-1", "timestamp": "2026-12-01T10:06:00Z", "cwd": str(tmp_path), "isSidechain": True,
         "message": {"role": "assistant", "model": "sidechain-model", "content": [{"type": "text", "text": "sidechain noise"}]}},
        {"type": "user", "sessionId": "claude-msg-1", "timestamp": "2026-12-01T10:00:00Z", "cwd": str(tmp_path), "isSidechain": False,
         "message": {"role": "user", "content": "do thing"}},
        {"type": "assistant", "sessionId": "claude-msg-1", "timestamp": "2026-12-01T10:05:00Z", "cwd": str(tmp_path), "isSidechain": False,
         "message": {"role": "assistant", "model": "claude-sonnet-4", "content": [{"type": "text", "text": "done"}]}},
    ]
    project_folder = str(tmp_path).replace("/", "-")
    session_file = sessions_dir / project_folder / "claude-msg-1.jsonl"
    session_file.parent.mkdir(parents=True, exist_ok=True)
    session_file.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")
    client = ClaudeCodeClient()
    messages = client.all_messages("claude-msg-1", cwd=str(tmp_path))
    texts = [p.get("text", "") for m in messages for p in m["parts"]]
    assert "do thing" in texts
    assert "done" in texts
    assert "sidechain noise" not in texts
    roles = [m["role"] for m in messages]
    assert roles == ["user", "assistant"]
    recent = client.recent_messages("claude-msg-1", cwd=str(tmp_path), limit=1)
    assert recent[0]["role"] == "assistant"
    assert recent[0]["parts"][0]["text"] == "done"


def test_sessions_in_worktree_matches_symlinked_worktree_path(monkeypatch, tmp_path):
    real_worktree = tmp_path / "real-worktree"
    real_worktree.mkdir()
    link_worktree = tmp_path / "link-worktree"
    link_worktree.symlink_to(real_worktree, target_is_directory=True)

    _setup_fake(monkeypatch, tmp_path, "good")
    monkeypatch.setenv("CLAUDE_TEST_CWD", str(real_worktree))
    client = ClaudeCodeClient()
    handle = client.run("claude-sonnet-4-6", "hello", cwd=str(real_worktree))
    handle.proc.wait(timeout=5)
    assert handle.proc.returncode == 0

    matches = client.sessions_in_worktree(str(link_worktree), cwd=str(real_worktree))
    ids = {m["id"] for m in matches}
    assert "sess_test_1" in ids


def test_delete_session_removes_file(monkeypatch, tmp_path):
    _setup_fake(monkeypatch, tmp_path, "good")
    client = ClaudeCodeClient()
    handle = client.run("claude-sonnet-4", "hello", cwd=str(tmp_path))
    handle.proc.wait(timeout=5)
    sessions_root = Path(os.environ.get("CLAUDE_SESSIONS_DIR") or str(tmp_path / "claude-projects"))
    session_file = next(sessions_root.rglob("sess_test_1.jsonl"))
    assert session_file.exists()
    assert client.delete_session("sess_test_1", cwd=str(tmp_path)) is True
    assert not session_file.exists()
    assert client.delete_session("sess_test_1", cwd=str(tmp_path)) is False


def test_auth_file_constant_points_at_claude_dot_credentials():
    assert str(DEFAULT_AUTH_FILE).endswith("/.claude/.credentials.json")
    assert str(DEFAULT_SESSIONS_DIR).endswith("/.claude/projects")
