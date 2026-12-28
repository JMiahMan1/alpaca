"""CodexClient: command construction, run/probe, session files.

Hermetic by construction: a fake ``codex`` executable refuses unknown
options with exit 2 (like the real CLI), records its argv, prints recorded
NDJSON event lines, and writes session files into an isolated
CODEX_SESSIONS_DIR under <year>/<month>/<day>/rollout-*.jsonl. No real
Codex, no real provider, no network.
"""

from __future__ import annotations

import json
import os
import stat
import time
from pathlib import Path

from curator.codex_client import (
    DEFAULT_AUTH_FILE,
    DEFAULT_SESSIONS_DIR,
    CodexClient,
    codex_command,
)

GOOD_EVENTS = [
    {"type": "thread.started", "thread_id": "sess_test_1", "cwd": "/tmp/x", "model": "gpt-5"},
    {"type": "message.delta", "id": "item_0", "delta": {"type": "text", "text": "OK - task complete"}},
    {"type": "token_count", "usage": {"input_tokens": 100, "output_tokens": 20}},
]

PROVIDER_LIMIT_EVENT = {
    "type": "error",
    "message": "Rate limit exceeded: free-models-per-day-high-balance.",
}

FAKE_CODEX = r'''#!/usr/bin/env python3
import json, os, sys, time
argv = sys.argv[1:]
argv_file = os.environ.get('CODEX_TEST_ARGV_FILE')
if argv_file:
    with open(argv_file, 'w', encoding='utf-8') as fh:
        json.dump(argv, fh)

# Refuse unknown options with exit 2, like the real CLI.
# codex exec [OPTIONS] [PROMPT]; codex exec resume [OPTIONS] [SESSION_ID] [PROMPT]
# Shared options go before the word resume.
FLAGS = {'--json'}
VALUE_OPTIONS = {'--sandbox', '-C', '--model'}
SUBCOMMANDS = {'exec', 'resume'}
i = 0
while i < len(argv):
    a = argv[i]
    if a in SUBCOMMANDS:
        i += 1
        continue
    if a == '-':
        i += 1
        continue
    if a.startswith('--') and a not in FLAGS and a not in VALUE_OPTIONS:
        print('error: unexpected argument: ' + a, file=sys.stderr)
        raise SystemExit(2)
    if a.startswith('-') and not a.startswith('--') and a not in VALUE_OPTIONS:
        print('error: unexpected argument: ' + a, file=sys.stderr)
        raise SystemExit(2)
    if a in VALUE_OPTIONS:
        if i + 1 >= len(argv):
            print('error: option ' + a + ' requires a value', file=sys.stderr)
            raise SystemExit(2)
        i += 2
        continue
    i += 1

# consume stdin so the caller can close it
try:
    sys.stdin.read()
except Exception:
    pass

# session id: positional after 'resume', else env default
session_id = os.environ.get('CODEX_TEST_SESSION_ID', 'sess_test_1')
resume = False
for i, a in enumerate(argv):
    if a == 'resume':
        resume = True
    elif resume and not a.startswith('-') and a != '--json':
        session_id = a
        break

behavior = os.environ.get('CODEX_TEST_BEHAVIOR', 'good')

def emit(obj):
    print(json.dumps(obj), flush=True)

def write_session(text):
    sessions_root = os.environ.get('CODEX_SESSIONS_DIR', '')
    if not sessions_root:
        return
    day_dir = os.path.join(sessions_root, '2026', '12', '26')
    os.makedirs(day_dir, exist_ok=True)
    lines = [
        {'type': 'thread.started', 'thread_id': session_id, 'cwd': os.getcwd(), 'model': 'gpt-5'},
        {'type': 'message.delta', 'id': 'item_0', 'delta': {'type': 'text', 'text': text}},
        {'type': 'token_count', 'usage': {'input_tokens': 100, 'output_tokens': 20}},
    ]
    path = os.path.join(day_dir, 'rollout-' + session_id + '.jsonl')
    with open(path, 'w', encoding='utf-8') as fh:
        for line in lines:
            fh.write(json.dumps(line) + '\n')

if behavior == 'good':
    write_session('OK - task complete')
    for line in json.loads(os.environ.get('CODEX_TEST_EVENTS', '[]')):
        emit(line)
    raise SystemExit(0)
if behavior == 'resume':
    write_session('continued OK')
    for line in json.loads(os.environ.get('CODEX_TEST_EVENTS', '[]')):
        emit(line)
    raise SystemExit(0)
if behavior == 'provider_limit':
    emit(json.loads(os.environ.get('CODEX_TEST_ERROR_EVENT', '{}')))
    raise SystemExit(1)
if behavior == 'crash':
    emit({'type': 'thread.started', 'thread_id': 'sess_crash_1', 'cwd': '/tmp/x', 'model': 'gpt-5'})
    sys.stdout.flush()
    raise SystemExit(2)
if behavior == 'hang':
    emit({'type': 'thread.started', 'thread_id': 'sess_hang_1', 'cwd': '/tmp/x', 'model': 'gpt-5'})
    sys.stdout.flush()
    while True:
        time.sleep(1)
raise SystemExit(3)
'''


def _write_fake_codex(path: Path) -> Path:
    script = path / "codex"
    script.write_text(FAKE_CODEX, encoding="utf-8")
    script.chmod(script.stat().st_mode | stat.S_IEXEC)
    return script


def _setup_fake(monkeypatch, tmp_path: Path, behavior: str, *, session_id: str = "sess_test_1") -> Path:
    fake = _write_fake_codex(tmp_path)
    sessions_dir = tmp_path / "codex-sessions"
    sessions_dir.mkdir(exist_ok=True)
    home = tmp_path / "home"
    home.mkdir(parents=True, exist_ok=True)
    (home / ".codex").mkdir(parents=True, exist_ok=True)
    (home / ".codex" / "auth.json").write_text("{}", encoding="utf-8")
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("CODEX_BIN", str(fake))
    monkeypatch.setenv("CODEX_SESSIONS_DIR", str(sessions_dir))
    monkeypatch.setenv("CODEX_TEST_BEHAVIOR", behavior)
    monkeypatch.setenv("CODEX_TEST_SESSION_ID", session_id)
    monkeypatch.setenv("CODEX_TEST_EVENTS", json.dumps(GOOD_EVENTS))
    monkeypatch.setenv("CODEX_TEST_ERROR_EVENT", json.dumps(PROVIDER_LIMIT_EVENT))
    argv_file = tmp_path / "argv.json"
    monkeypatch.setenv("CODEX_TEST_ARGV_FILE", str(argv_file))
    return argv_file


def test_codex_command_is_exec_json():
    argv = codex_command()
    assert argv[0] == "codex"
    assert argv[1:3] == ["exec", "--json"]
    assert "--sandbox" in argv
    assert "workspace-write" in argv
    assert "-C" in argv
    assert argv[-1] == "-"
    assert "resume" not in argv
    assert "--model" not in argv
    assert "--timeout" not in argv


def test_codex_command_resume_uses_exec_resume_json():
    argv = codex_command(session_id="sess_resume_1", resume=True)
    assert argv[0] == "codex"
    assert argv[1] == "exec"
    assert "resume" in argv
    ridx = argv.index("resume")
    assert argv[ridx + 1] == "sess_resume_1"
    assert "--json" in argv
    assert argv[-1] == "-"
    assert "--timeout" not in argv


def test_codex_command_model_and_no_timeout():
    argv = codex_command(model="gpt-5")
    assert "--model" in argv
    midx = argv.index("--model")
    assert argv[midx + 1] == "gpt-5"
    assert "--timeout" not in argv


def test_codex_command_resume_model_before_resume():
    # Shared options go before the word resume (codex exec resume --help rule).
    argv = codex_command(model="gpt-5", session_id="sess_x", resume=True)
    assert "--model" in argv
    midx = argv.index("--model")
    ridx = argv.index("resume")
    assert midx < ridx
    assert argv[ridx + 1] == "sess_x"


def test_good_run_writes_log_and_records_events(monkeypatch, tmp_path):
    argv_file = _setup_fake(monkeypatch, tmp_path, "good")
    client = CodexClient()
    log = tmp_path / "run.log"
    handle = client.run(
        "gpt-5",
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
    assert '"type": "thread.started"' in text
    assert '"type": "message.delta"' in text
    assert '"type": "token_count"' in text
    argv = json.loads(argv_file.read_text(encoding="utf-8"))
    assert argv[0:2] == ["exec", "--json"]
    assert "--sandbox" in argv
    assert "--timeout" not in argv


def test_resume_passes_session_id(monkeypatch, tmp_path):
    argv_file = _setup_fake(monkeypatch, tmp_path, "resume", session_id="sess_resume_1")
    client = CodexClient()
    log = tmp_path / "run.log"
    handle = client.run(
        "gpt-5",
        "continue",
        cwd=str(tmp_path),
        log_path=log,
        session_id="sess_resume_1",
    )
    handle.proc.wait(timeout=5)
    argv = json.loads(argv_file.read_text(encoding="utf-8"))
    assert "resume" in argv
    ridx = argv.index("resume")
    assert argv[ridx + 1] == "sess_resume_1"


def test_run_without_log_path_returns_usable_handle(monkeypatch, tmp_path):
    _setup_fake(monkeypatch, tmp_path, "good", session_id="sess_nolog_1")
    client = CodexClient()
    handle = client.run(
        "gpt-5",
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
    client = CodexClient()
    log = tmp_path / "run.log"
    handle = client.run(
        "gpt-5",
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
    client = CodexClient()
    log = tmp_path / "run.log"
    handle = client.run(
        "gpt-5",
        "hello",
        cwd=str(tmp_path),
        log_path=log,
    )
    code = handle.proc.wait(timeout=5)
    assert code == 2
    text = log.read_text(encoding="utf-8")
    assert '"type": "thread.started"' in text


def test_stop_terminates_hanging_run(monkeypatch, tmp_path):
    _setup_fake(monkeypatch, tmp_path, "hang")
    client = CodexClient()
    log = tmp_path / "run.log"
    handle = client.run(
        "gpt-5",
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
    client = CodexClient()
    log = tmp_path / "run.log"
    handle = client.run(
        "gpt-5",
        "hello",
        cwd=str(tmp_path),
        log_path=log,
        session_id="sess_stop_1",
    )
    time.sleep(0.2)
    assert handle.proc.poll() is None
    assert client.interrupt_session("sess_stop_1", cwd=str(tmp_path)) is True
    assert handle.proc.poll() is not None


def test_probe_returns_recorded_output(monkeypatch, tmp_path):
    argv_file = _setup_fake(monkeypatch, tmp_path, "good")
    home = tmp_path / "home"
    home.mkdir(parents=True, exist_ok=True)
    (home / ".codex").mkdir(parents=True, exist_ok=True)
    (home / ".codex" / "auth.json").write_text("{}", encoding="utf-8")
    monkeypatch.setenv("HOME", str(home))
    client = CodexClient()
    result = client.probe(
        "gpt-5",
        "probe prompt",
        cwd=str(tmp_path),
        timeout=20.0,
    )
    assert result.returncode == 0
    assert '"type": "thread.started"' in result.stdout
    argv = json.loads(argv_file.read_text(encoding="utf-8"))
    assert argv[0:2] == ["exec", "--json"]
    assert "--timeout" not in argv


def test_probe_resume_uses_exec_resume_json(monkeypatch, tmp_path):
    _setup_fake(monkeypatch, tmp_path, "good")
    client = CodexClient()
    client.probe(
        "gpt-5",
        "probe prompt",
        cwd=str(tmp_path),
        timeout=20.0,
        session_id="sess_probe_resume",
    )
    argv = json.loads(Path(tmp_path / "argv.json").read_text(encoding="utf-8"))
    assert "resume" in argv
    assert "--json" in argv


def test_list_sessions_reads_jsonl_files(monkeypatch, tmp_path):
    _setup_fake(monkeypatch, tmp_path, "good")
    client = CodexClient()
    handle = client.run("gpt-5", "hello", cwd=str(tmp_path))
    handle.proc.wait(timeout=5)
    sessions = client.list_sessions(cwd=str(tmp_path))
    assert len(sessions) >= 1
    ids = [s["id"] for s in sessions]
    assert "sess_test_1" in ids


def test_session_detail_returns_messages_and_tokens(monkeypatch, tmp_path):
    _setup_fake(monkeypatch, tmp_path, "good")
    client = CodexClient()
    handle = client.run("gpt-5", "hello", cwd=str(tmp_path))
    handle.proc.wait(timeout=5)
    detail = client.session_detail("sess_test_1", cwd=str(tmp_path))
    assert detail is not None
    assert detail["id"] == "sess_test_1"
    assert detail["tokens"] is not None
    assert detail["tokens"]["input"] == 100
    assert detail["tokens"]["output"] == 20
    assert any(p["type"] == "text" and "task complete" in p["text"] for p in detail["messages"])


def test_last_message_returns_assistant_text(monkeypatch, tmp_path):
    _setup_fake(monkeypatch, tmp_path, "good")
    client = CodexClient()
    handle = client.run("gpt-5", "hello", cwd=str(tmp_path))
    handle.proc.wait(timeout=5)
    msg = client.last_message("sess_test_1", cwd=str(tmp_path))
    assert msg is not None
    assert msg["role"] == "assistant"
    assert "task complete" in msg["parts"][0]["text"]


def test_session_tokens_returns_total(monkeypatch, tmp_path):
    _setup_fake(monkeypatch, tmp_path, "good")
    client = CodexClient()
    handle = client.run("gpt-5", "hello", cwd=str(tmp_path))
    handle.proc.wait(timeout=5)
    total = client.session_tokens("sess_test_1", cwd=str(tmp_path))
    assert total == 120


def test_codex_session_summary_reads_real_format(monkeypatch, tmp_path):
    """Assert list_sessions and session_detail work with the repo's recorded rollout format.
    See tests/test_curator_harness_history.py::test_codex_session_summary_filters_types_and_reads_cwd.
    """
    # Set up CODEX_SESSIONS_DIR so list_sessions reads from our test dir
    sessions_dir = tmp_path / "codex-sessions"
    sessions_dir.mkdir(parents=True)
    monkeypatch.setenv("CODEX_SESSIONS_DIR", str(sessions_dir))

    rows = [
        {"type": "session_meta", "payload": {"id": "codex-sess-1", "timestamp": "2026-12-23T09:00:00Z", "cwd": str(tmp_path), "model_provider": "openai"}},
        {"type": "turn_context", "payload": {"model": "gpt-5-codex"}},
        {"type": "response_item", "timestamp": "2026-12-23T09:01:00Z", "payload": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "do thing"}]}},
        {"type": "response_item", "timestamp": "2026-12-23T09:02:00Z", "payload": {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "done"}]}},
        {"type": "response_item", "timestamp": "2026-12-23T09:02:30Z", "payload": {"type": "function_call", "name": "ls", "arguments": "{}"}},
        {"type": "response_item", "timestamp": "2026-12-23T09:02:31Z", "payload": {"type": "function_call_output", "output": "ok"}},
        {"type": "response_item", "timestamp": "2026-12-23T09:02:32Z", "payload": {"type": "reasoning", "summary": []}},
        {"type": "event_msg", "payload": {"type": "token_count", "info": {"total_token_usage": {"input_tokens": 300, "output_tokens": 500}}}},
        {"type": "response_item", "timestamp": "2026-12-23T09:03:00Z", "payload": {"type": "message", "role": "developer", "content": [{"type": "input_text", "text": "system"}]}},
    ]
    # Write session file in the rollout/YYYY/MM/DD/rollout-session_id.jsonl format
    root = sessions_dir / "2026" / "12" / "26"
    root.mkdir(parents=True)
    (root / "rollout-codex-sess-1.jsonl").write_text(
        "\n".join(json.dumps(row) for row in rows), encoding="utf-8"
    )
    client = CodexClient()
    sessions = client.list_sessions(cwd=str(tmp_path))
    assert len(sessions) == 1
    session = sessions[0]
    assert session["id"] == "codex-sess-1"
    assert session["directory"] == str(tmp_path)
    assert session["model"] == "gpt-5-codex"
    detail = client.session_detail("codex-sess-1", cwd=str(tmp_path))
    assert detail is not None
    assert detail["id"] == "codex-sess-1"
    assert any(p["type"] == "text" and "do thing" in p["text"] for p in detail["messages"])
    assert any(p["type"] == "text" and "done" in p["text"] for p in detail["messages"])
    # Verify token counts from the token_count event_msg
    assert detail.get("tokens") == {"input": 300, "output": 500}


def test_codex_last_message_reads_recorded_format(monkeypatch, tmp_path):
    """last_message returns the last assistant text from a recorded rollout file."""
    sessions_dir = tmp_path / "codex-sessions"
    sessions_dir.mkdir(parents=True)
    monkeypatch.setenv("CODEX_SESSIONS_DIR", str(sessions_dir))
    rows = [
        {"type": "session_meta", "payload": {"id": "codex-last-1", "timestamp": "2026-12-23T09:00:00Z", "cwd": str(tmp_path), "model_provider": "openai"}},
        {"type": "turn_context", "payload": {"model": "gpt-5-codex"}},
        {"type": "response_item", "timestamp": "2026-12-23T09:01:00Z", "payload": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "do thing"}]}},
        {"type": "response_item", "timestamp": "2026-12-23T09:02:00Z", "payload": {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "done"}]}},
    ]
    root = sessions_dir / "2026" / "12" / "26"
    root.mkdir(parents=True)
    (root / "rollout-codex-last-1.jsonl").write_text(
        "\n".join(json.dumps(row) for row in rows), encoding="utf-8"
    )
    client = CodexClient()
    msg = client.last_message("codex-last-1", cwd=str(tmp_path))
    assert msg is not None
    assert msg["role"] == "assistant"
    assert msg["parts"][0]["text"] == "done"


def test_codex_all_messages_reads_recorded_format(monkeypatch, tmp_path):
    """all_messages surfaces real question/answer rows with correct roles from a recorded rollout file."""
    sessions_dir = tmp_path / "codex-sessions"
    sessions_dir.mkdir(parents=True)
    monkeypatch.setenv("CODEX_SESSIONS_DIR", str(sessions_dir))
    rows = [
        {"type": "session_meta", "payload": {"id": "codex-all-1", "timestamp": "2026-12-23T09:00:00Z", "cwd": str(tmp_path), "model_provider": "openai"}},
        {"type": "turn_context", "payload": {"model": "gpt-5-codex"}},
        {"type": "response_item", "timestamp": "2026-12-23T09:01:00Z", "payload": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "do thing"}]}},
        {"type": "response_item", "timestamp": "2026-12-23T09:02:00Z", "payload": {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "done"}]}},
        # Non-message rows must be skipped.
        {"type": "response_item", "timestamp": "2026-12-23T09:02:30Z", "payload": {"type": "function_call", "name": "ls", "arguments": "{}"}},
    ]
    root = sessions_dir / "2026" / "12" / "26"
    root.mkdir(parents=True)
    (root / "rollout-codex-all-1.jsonl").write_text(
        "\n".join(json.dumps(row) for row in rows), encoding="utf-8"
    )
    client = CodexClient()
    messages = client.all_messages("codex-all-1", cwd=str(tmp_path))
    roles = [m["role"] for m in messages]
    assert roles == ["user", "assistant"]
    texts = [p.get("text", "") for m in messages for p in m["parts"]]
    assert "do thing" in texts
    assert "done" in texts


def test_codex_session_tokens_uses_last_cumulative_total(monkeypatch, tmp_path):
    """session_tokens returns the last cumulative token_count total, not the sum of all rows."""
    sessions_dir = tmp_path / "codex-sessions"
    sessions_dir.mkdir(parents=True)
    monkeypatch.setenv("CODEX_SESSIONS_DIR", str(sessions_dir))
    rows = [
        {"type": "session_meta", "payload": {"id": "codex-tok-1", "timestamp": "2026-12-23T09:00:00Z", "cwd": str(tmp_path), "model_provider": "openai"}},
        {"type": "turn_context", "payload": {"model": "gpt-5-codex"}},
        {"type": "event_msg", "payload": {"type": "token_count", "info": {"total_token_usage": {"input_tokens": 100, "output_tokens": 50}}}},
        {"type": "event_msg", "payload": {"type": "token_count", "info": {"total_token_usage": {"input_tokens": 300, "output_tokens": 500}}}},
    ]
    root = sessions_dir / "2026" / "12" / "26"
    root.mkdir(parents=True)
    (root / "rollout-codex-tok-1.jsonl").write_text(
        "\n".join(json.dumps(row) for row in rows), encoding="utf-8"
    )
    client = CodexClient()
    total = client.session_tokens("codex-tok-1", cwd=str(tmp_path))
    # Last cumulative total = 800 (300+500), not the sum 950 (150+800).
    assert total == 800


def test_delete_session_removes_file(monkeypatch, tmp_path):
    _setup_fake(monkeypatch, tmp_path, "good")
    client = CodexClient()
    handle = client.run("gpt-5", "hello", cwd=str(tmp_path))
    handle.proc.wait(timeout=5)
    sessions_dir = Path(os.environ.get("CODEX_SESSIONS_DIR") or str(tmp_path / "codex-sessions"))
    session_file = next(sessions_dir.rglob("rollout-sess_test_1.jsonl"))
    assert session_file.exists()
    assert client.delete_session("sess_test_1", cwd=str(tmp_path)) is True
    assert not session_file.exists()
    assert client.delete_session("sess_test_1", cwd=str(tmp_path)) is False


def test_interrupt_unknown_session_returns_false(monkeypatch, tmp_path):
    _setup_fake(monkeypatch, tmp_path, "good")
    client = CodexClient()
    assert client.interrupt_session("no-such-session", cwd=str(tmp_path)) is False


def test_sessions_in_worktree_filters_by_directory(monkeypatch, tmp_path):
    _setup_fake(monkeypatch, tmp_path, "good")
    client = CodexClient()
    # Run the fake so a real session file is written for this worktree.
    handle = client.run("gpt-5", "hello", cwd=str(tmp_path))
    handle.proc.wait(timeout=5)
    assert handle.proc.returncode == 0
    # Manually record a second session whose directory differs.
    sessions_dir = Path(os.environ["CODEX_SESSIONS_DIR"])
    other = sessions_dir / "2026" / "12" / "26" / "rollout-other-sess.jsonl"
    other.parent.mkdir(parents=True, exist_ok=True)
    other.write_text(
        "\n".join(
            json.dumps(row)
            for row in [
                {"type": "session_meta", "payload": {"id": "other-sess", "timestamp": "2026-12-23T09:00:00Z", "cwd": "/somewhere/else", "model_provider": "openai"}},
                {"type": "turn_context", "payload": {"model": "gpt-5"}},
                {"type": "response_item", "timestamp": "2026-12-23T09:01:00Z", "payload": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "hi"}]}},
            ]
        ),
        encoding="utf-8",
    )
    matches = client.sessions_in_worktree(str(tmp_path), cwd=str(tmp_path))
    ids = {m["id"] for m in matches}
    assert "sess_test_1" in ids
    assert "other-sess" not in ids
    assert all(os.path.normpath(m.get("directory") or "") == os.path.normpath(str(tmp_path)) for m in matches)


def test_sessions_in_worktree_matches_symlinked_worktree_path(monkeypatch, tmp_path):
    real_worktree = tmp_path / "real-worktree"
    real_worktree.mkdir()
    link_worktree = tmp_path / "link-worktree"
    link_worktree.symlink_to(real_worktree, target_is_directory=True)

    _setup_fake(monkeypatch, tmp_path, "good")
    client = CodexClient()
    # Run the fake in the real worktree so the session records the real path.
    handle = client.run("gpt-5", "hello", cwd=str(real_worktree))
    handle.proc.wait(timeout=5)
    assert handle.proc.returncode == 0

    # Query via the symlinked path; canonicalization must resolve it.
    matches = client.sessions_in_worktree(str(link_worktree), cwd=str(real_worktree))
    ids = {m["id"] for m in matches}
    assert "sess_test_1" in ids


def test_sessions_in_worktree_skips_session_with_empty_directory(monkeypatch, tmp_path):
    """A session with no cwd must not match the process cwd via canonical('')."""
    sessions_dir = tmp_path / "codex-sessions"
    sessions_dir.mkdir(parents=True)
    monkeypatch.setenv("CODEX_SESSIONS_DIR", str(sessions_dir))
    # Session meta has no cwd.
    rows = [
        {"type": "session_meta", "payload": {"id": "no-cwd-sess", "timestamp": "2026-12-23T09:00:00Z", "model_provider": "openai"}},
        {"type": "turn_context", "payload": {"model": "gpt-5"}},
        {"type": "response_item", "timestamp": "2026-12-23T09:01:00Z", "payload": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "hi"}]}},
    ]
    path = sessions_dir / "2026" / "12" / "26" / "rollout-no-cwd-sess.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")

    client = CodexClient()
    # Without the guard, canonical('') resolves to the process cwd and would match.
    matches = client.sessions_in_worktree(os.getcwd(), cwd=str(tmp_path))
    ids = {m["id"] for m in matches}
    assert "no-cwd-sess" not in ids


def test_auth_file_constant_points_at_codex_auth_json():
    assert str(DEFAULT_AUTH_FILE).endswith("/.codex/auth.json")
    assert str(DEFAULT_SESSIONS_DIR).endswith("/.codex/sessions")

def test_probe_says_not_installed_when_binary_missing(monkeypatch, tmp_path):
    _setup_fake(monkeypatch, tmp_path, "good")
    monkeypatch.setenv("CODEX_BIN", str(tmp_path / "missing" / "codex"))
    client = CodexClient()
    result = client.probe("gpt-5", "probe prompt", cwd=str(tmp_path), timeout=20.0)
    assert result.returncode == 1
    assert result.stderr == "not installed"
    assert not (tmp_path / "argv.json").exists()


def test_probe_says_not_signed_in_when_auth_missing(monkeypatch, tmp_path):
    _setup_fake(monkeypatch, tmp_path, "good")
    home = tmp_path / "signed-out"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    client = CodexClient()
    result = client.probe("gpt-5", "probe prompt", cwd=str(tmp_path), timeout=20.0)
    assert result.returncode == 1
    assert result.stderr == "not signed in"
    assert not (tmp_path / "argv.json").exists()


def test_run_raises_not_installed_instead_of_spawning(monkeypatch, tmp_path):
    _setup_fake(monkeypatch, tmp_path, "good")
    monkeypatch.setenv("CODEX_BIN", str(tmp_path / "missing" / "codex"))
    client = CodexClient()
    try:
        client.run("gpt-5", "hello", cwd=str(tmp_path))
    except RuntimeError as exc:
        assert str(exc) == "not installed"
    else:
        raise AssertionError("run() should refuse when the CLI is missing")


def test_run_raises_not_signed_in_instead_of_spawning(monkeypatch, tmp_path):
    _setup_fake(monkeypatch, tmp_path, "good")
    home = tmp_path / "signed-out"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    client = CodexClient()
    try:
        client.run("gpt-5", "hello", cwd=str(tmp_path))
    except RuntimeError as exc:
        assert str(exc) == "not signed in"
    else:
        raise AssertionError("run() should refuse when the CLI is signed out")
