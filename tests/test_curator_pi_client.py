"""PiClient: command construction, session-file reading, run/resume/cancel.

Hermetic by construction: a fake ``pi`` script records its argv and writes a
session file like the real PI does, and every session file is a fixture in a
temporary directory. No test shells out to the real PI or opens a socket.
"""

from __future__ import annotations

import json
import stat
import time
from pathlib import Path
from typing import Any

import pytest

from curator.harness import canonical, detect_tool_loop, running_shell_tool_secs
from curator.pi_client import (
    PiClient,
    default_agent_dir,
    default_sessions_dir,
    iso_to_epoch,
    pi_command,
    read_entries,
    split_model,
)

# The fake PI: records its argv, writes a session file with a header and one
# assistant message under the sessions root, then emits JSONL events on stdout.
FAKE_PI = """#!/bin/sh
printf '%s\\n' "$@" > "$PI_TEST_ARGV_FILE"
SESSION_ID="fake-session-1"
SESSION_FILE="$PI_TEST_SESSIONS/--fake-group--/2026-01-01T00-00-00_${SESSION_ID}.jsonl"
mkdir -p "$(dirname "$SESSION_FILE")"
NOW="$(date -u +%Y-%m-%dT%H:%M:%S.000Z)"
{
  printf '{"type":"session","version":3,"id":"%s","timestamp":"%s","cwd":"%s"}\\n' "$SESSION_ID" "$NOW" "$PWD"
  printf '{"type":"message","id":"e1","parentId":"","timestamp":"%s","message":{"role":"user","content":[{"type":"text","text":"do it"}]}}\\n' "$NOW"
  printf '{"type":"message","id":"e2","parentId":"e1","timestamp":"%s","message":{"role":"assistant","api":"openai","provider":"openrouter","model":"test","content":[{"type":"text","text":"working on it"}]}}\\n' "$NOW"
} > "$SESSION_FILE"
printf '{"type":"agent_start"}\\n'
printf '{"type":"agent_end","messages":[]}\\n'
exit 0
"""

# Fake PI RPC: speaks JSONL commands/responses on stdin/stdout, writes a session
# file, and records argv/commands for assertions.
FAKE_PI_RPC = r"""#!/usr/bin/env python3
import json, os, sys, time, threading
argv_file = os.environ["PI_TEST_ARGV_FILE"]
sessions = os.environ["PI_TEST_SESSIONS"]
cmd_log = os.environ.get("PI_TEST_CMD_LOG")
session_id = os.environ.get("PI_TEST_SESSION_ID", "rpc-session-1")
cwd = os.getcwd()
with open(argv_file, "w") as f:
    for a in sys.argv[1:]:
        f.write(a + "\n")
session_dir = os.path.join(sessions, "--fake-group--")
os.makedirs(session_dir, exist_ok=True)
session_file = os.path.join(session_dir, f"2026-01-01T00-00-00_{session_id}.jsonl")
now = "2026-01-01T00:00:00.000Z"
with open(session_file, "w") as f:
    f.write(json.dumps({"type":"session","version":3,"id":session_id,"timestamp":now,"cwd":cwd}) + "\n")
    f.write(json.dumps({"type":"message","id":"e1","parentId":"","timestamp":now,"message":{"role":"user","content":[{"type":"text","text":"hi"}]}}) + "\n")
    f.write(json.dumps({"type":"message","id":"e2","parentId":"e1","timestamp":now,"message":{"role":"assistant","content":[{"type":"text","text":"hello"}]}}) + "\n")

streaming = False
prompt_seen = False
lock = threading.Lock()

def emit(obj):
    sys.stdout.write(json.dumps(obj, separators=(",", ":")) + "\n")
    sys.stdout.flush()

def log_cmd(obj):
    if not cmd_log:
        return
    with open(cmd_log, "a") as f:
        f.write(json.dumps(obj, separators=(",", ":")) + "\n")

def finish_prompt():
    global streaming
    time.sleep(0.1)
    emit({"type":"agent_start"})
    time.sleep(0.1)
    emit({"type":"message_update","assistantMessageEvent":{"type":"text_delta","delta":"hello"}})
    time.sleep(0.1)
    emit({"type":"agent_end","messages":[]})
    with lock:
        streaming = False

for line in sys.stdin:
    line=line.strip()
    if not line:
        continue
    try:
        cmd = json.loads(line)
    except Exception:
        continue
    log_cmd(cmd)
    typ = cmd.get("type")
    cid = cmd.get("id")
    if typ == "get_state":
        with lock:
            st = streaming
        emit({"type":"response","id":cid,"command":"get_state","success":True,"data":{"model":None,"thinkingLevel":"off","isStreaming":st,"isCompacting":False,"steeringMode":"all","followUpMode":"all","sessionFile":session_file,"sessionId":session_id,"autoCompactionEnabled":True,"messageCount":2,"pendingMessageCount":0}})
    elif typ == "prompt":
        with lock:
            streaming = True
            prompt_seen = True
        emit({"type":"response","id":cid,"command":"prompt","success":True})
        threading.Thread(target=finish_prompt, daemon=True).start()
    elif typ == "steer":
        emit({"type":"response","id":cid,"command":"steer","success":True})
    elif typ == "follow_up":
        emit({"type":"response","id":cid,"command":"follow_up","success":True})
    elif typ == "abort":
        with lock:
            streaming = False
        emit({"type":"response","id":cid,"command":"abort","success":True})
    elif typ == "get_messages":
        msgs = [
            {"role":"user","content":[{"type":"text","text":"hi"}],"timestamp":1},
            {"role":"assistant","content":[{"type":"text","text":"hello"}],"provider":"openrouter","model":"test","api":"openai","usage":{"input":1,"output":1,"totalTokens":2},"stopReason":"stop","timestamp":2},
        ]
        emit({"type":"response","id":cid,"command":"get_messages","success":True,"data":{"messages":msgs}})
    elif typ == "set_model":
        emit({"type":"response","id":cid,"command":"set_model","success":True,"data":{"provider":cmd.get("provider"),"id":cmd.get("modelId")}})
    elif typ == "set_thinking_level":
        emit({"type":"response","id":cid,"command":"set_thinking_level","success":True})
    elif typ == "set_steering_mode":
        emit({"type":"response","id":cid,"command":"set_steering_mode","success":True})
    elif typ == "set_follow_up_mode":
        emit({"type":"response","id":cid,"command":"set_follow_up_mode","success":True})
    elif typ == "switch_session":
        emit({"type":"response","id":cid,"command":"switch_session","success":True,"data":{"cancelled":False}})
    elif typ == "new_session":
        emit({"type":"response","id":cid,"command":"new_session","success":True,"data":{"cancelled":False}})
    else:
        emit({"type":"response","id":cid,"command":typ,"success":False,"error":f"unsupported:{typ}"})
"""


def fake_pi(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sessions_dir: Path) -> tuple[Path, Path]:
    """Install a fake ``pi`` binary; returns (binary path, argv capture path)."""
    binary = tmp_path / "fake-pi"
    binary.write_text(FAKE_PI, encoding="utf-8")
    binary.chmod(binary.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    argv_file = tmp_path / "pi-argv.txt"
    monkeypatch.setenv("PI_TEST_ARGV_FILE", str(argv_file))
    monkeypatch.setenv("PI_TEST_SESSIONS", str(sessions_dir))
    return binary, argv_file


def fake_pi_rpc(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sessions_dir: Path, *, session_id: str = "rpc-session-1") -> tuple[Path, Path, Path]:
    """Install a fake ``pi`` RPC binary; returns (binary, argv capture, command log)."""
    binary = tmp_path / "fake-pi-rpc"
    binary.write_text(FAKE_PI_RPC, encoding="utf-8")
    binary.chmod(binary.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    argv_file = tmp_path / "pi-rpc-argv.txt"
    cmd_log = tmp_path / "pi-rpc-cmds.jsonl"
    monkeypatch.setenv("PI_TEST_ARGV_FILE", str(argv_file))
    monkeypatch.setenv("PI_TEST_SESSIONS", str(sessions_dir))
    monkeypatch.setenv("PI_TEST_CMD_LOG", str(cmd_log))
    monkeypatch.setenv("PI_TEST_SESSION_ID", session_id)
    return binary, argv_file, cmd_log


def write_session(
    sessions_dir: Path,
    session_id: str,
    cwd: str,
    entries: list[dict[str, Any]],
    *,
    timestamp: str = "2026-01-01T00:00:00.000Z",
) -> Path:
    """One PI session file: a header plus the given entries."""
    directory = sessions_dir / "--fake-group--"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"2026-01-01T00-00-00_{session_id}.jsonl"
    header = {"type": "session", "version": 3, "id": session_id, "timestamp": timestamp, "cwd": cwd}
    lines = [json.dumps(header)] + [json.dumps(entry) for entry in entries]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def message_entry(entry_id: str, role: str, content: Any, timestamp: str) -> dict[str, Any]:
    return {
        "type": "message",
        "id": entry_id,
        "parentId": "",
        "timestamp": timestamp,
        "message": {"role": role, "content": content},
    }


# ------------------------------------------------------------------ argv shape


@pytest.mark.parametrize(
    ("native_id", "expected"),
    [
        ("openrouter/anthropic/claude-x", ("openrouter", "anthropic/claude-x")),
        ("nvidia/meta/llama-3.3-70b", ("nvidia", "meta/llama-3.3-70b")),
        ("opencode_zen/some-model", ("opencode", "some-model")),
        ("hf/some-model", ("huggingface", "some-model")),
        ("gemini/some-model", ("google", "some-model")),
        ("claude/some-model", ("anthropic", "some-model")),
        # A prefix PI does not know natively still passes through: the host's
        # models.json may define it as a custom provider.
        ("orcarouter/some/model", ("orcarouter", "some/model")),
        ("qwen3-30b--q4_k_m", ("", "qwen3-30b--q4_k_m")),
        ("", ("", "")),
    ],
)
def test_split_model_maps_provider_prefixes(native_id: str, expected: tuple[str, str]):
    assert split_model(native_id) == expected


def test_pi_command_carries_provider_model_and_json_mode():
    argv = pi_command("pi", "openrouter/deepseek/deepseek-v3")
    assert argv == [
        "pi",
        "--provider",
        "openrouter",
        "--model",
        "deepseek/deepseek-v3",
        "--print",
        "--mode",
        "json",
    ]


def test_pi_command_omits_provider_without_a_prefix():
    argv = pi_command("pi", "plain-model")
    assert "--provider" not in argv
    assert argv[:3] == ["pi", "--model", "plain-model"]


def test_pi_command_resume_adds_session():
    argv = pi_command("pi", "openrouter/x", session_id="abc-123")
    assert argv[-2:] == ["--session", "abc-123"]


# ------------------------------------------------------------- agent directory


def test_default_agent_dir_precedence(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("CURATOR_PI_HOME", raising=False)
    monkeypatch.delenv("PI_CODING_AGENT_DIR", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    assert default_agent_dir() == tmp_path / ".pi" / "agent"
    monkeypatch.setenv("PI_CODING_AGENT_DIR", str(tmp_path / "custom"))
    assert default_agent_dir() == tmp_path / "custom"
    monkeypatch.setenv("CURATOR_PI_HOME", str(tmp_path / "override"))
    assert default_agent_dir() == tmp_path / "override"


def test_default_sessions_dir_override(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("PI_CODING_AGENT_SESSION_DIR", raising=False)
    assert default_sessions_dir(tmp_path / "agent") == tmp_path / "agent" / "sessions"
    monkeypatch.setenv("PI_CODING_AGENT_SESSION_DIR", str(tmp_path / "elsewhere"))
    assert default_sessions_dir(tmp_path / "agent") == tmp_path / "elsewhere"


def test_iso_to_epoch_tolerates_malformed():
    assert iso_to_epoch("2026-01-01T00:00:00.000Z") == pytest.approx(1767225600.0)
    assert iso_to_epoch(None) is None
    assert iso_to_epoch("not a date") is None


# ------------------------------------------------------------------ run/probe


def test_probe_runs_pi_in_json_mode(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    sessions_dir = tmp_path / "sessions"
    binary, argv_file = fake_pi(tmp_path, monkeypatch, sessions_dir)
    client = PiClient(binary=str(binary), agent_dir=tmp_path / "agent", sessions_dir=sessions_dir)
    result = client.probe("openrouter/test-model", "say ok", cwd=str(tmp_path), timeout=10.0)
    assert result.returncode == 0
    assert "agent_start" in result.stdout
    argv = argv_file.read_text(encoding="utf-8").splitlines()
    assert argv[:2] == ["--provider", "openrouter"]
    assert "--model" in argv and "test-model" in argv
    assert "--print" in argv and "--mode" in argv and "json" in argv
    assert argv[-1] == "say ok"  # the prompt is the trailing positional


def test_run_streams_events_to_the_log_and_creates_a_session(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    worktree = tmp_path / "wt"
    worktree.mkdir()
    sessions_dir = tmp_path / "sessions"
    binary, argv_file, cmd_log = fake_pi_rpc(tmp_path, monkeypatch, sessions_dir, session_id="rpc-session-1")
    client = PiClient(binary=str(binary), agent_dir=tmp_path / "agent", sessions_dir=sessions_dir)
    log_path = tmp_path / "attempt.log"
    handle = client.run("openrouter/test-model", "do the thing", cwd=str(worktree), log_path=str(log_path))
    assert handle.wait(timeout=20.0) == 0
    log = log_path.read_text(encoding="utf-8")
    assert "agent_start" in log and "agent_end" in log
    argv = argv_file.read_text(encoding="utf-8").splitlines()
    # RPC mode: no --print, prompt is sent over stdin (not argv).
    assert argv[:2] == ["--provider", "openrouter"]
    assert "--model" in argv and "test-model" in argv
    assert "--mode" in argv and "rpc" in argv
    assert "--print" not in argv
    assert "do the thing" not in argv
    cmds = [json.loads(line) for line in cmd_log.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert any(c.get("type") == "prompt" and c.get("message") == "do the thing" for c in cmds)
    # The session the fake PI wrote is discoverable through the client.
    sessions = client.list_sessions(cwd=str(worktree))
    assert len(sessions) == 1
    raw = sessions[0]
    assert raw["id"] == "rpc-session-1"
    assert canonical(worktree) and raw["location"]["directory"]
    assert client.sessions_in_worktree(str(worktree)) == sessions
    # The watchdog's session helpers read the synthesized raw shape.
    from curator.harness import session_directory, session_updated

    assert session_directory(raw) == canonical(worktree)
    assert session_updated(raw) is not None


def test_run_resume_passes_the_session_flag(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    sessions_dir = tmp_path / "sessions"
    binary, argv_file, _cmd_log = fake_pi_rpc(tmp_path, monkeypatch, sessions_dir, session_id="old-session")
    client = PiClient(binary=str(binary), agent_dir=tmp_path / "agent", sessions_dir=sessions_dir)
    handle = client.run(
        "openrouter/test-model", "continue", cwd=str(tmp_path), session_id="old-session"
    )
    handle.wait(timeout=20.0)
    argv = argv_file.read_text(encoding="utf-8").splitlines()
    # RPC mode keeps --session; prompt is not a positional arg.
    assert "--session" in argv
    assert argv[argv.index("--session") + 1] == "old-session"
    assert "continue" not in argv
    assert "--mode" in argv and "rpc" in argv


def test_run_without_log_path_still_runs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    sessions_dir = tmp_path / "sessions"
    binary, _argv_file, _cmd_log = fake_pi_rpc(tmp_path, monkeypatch, sessions_dir)
    client = PiClient(binary=str(binary), agent_dir=tmp_path / "agent", sessions_dir=sessions_dir)
    handle = client.run("plain-model", "hello", cwd=str(tmp_path), log_path=None)
    assert handle.wait(timeout=20.0) == 0


# ------------------------------------------------------- session file reading


def test_last_message_synthesizes_the_watchdog_message_shape(tmp_path: Path):
    sessions_dir = tmp_path / "sessions"
    client = PiClient(agent_dir=tmp_path / "agent", sessions_dir=sessions_dir)
    write_session(
        sessions_dir,
        "sess-1",
        "/some/worktree",
        [
            message_entry(
                "a1",
                "assistant",
                [
                    {"type": "thinking", "thinking": "let me think"},
                    {"type": "text", "text": "running the tests"},
                    {
                        "type": "toolCall",
                        "id": "call-1",
                        "toolName": "bash",
                        "arguments": {"command": "pytest -q"},
                    },
                ],
                "2026-01-01T00:00:01.000Z",
            ),
            {
                "type": "message",
                "id": "t1",
                "parentId": "a1",
                "timestamp": "2026-01-01T00:00:05.000Z",
                "message": {
                    "role": "toolResult",
                    "toolCallId": "call-1",
                    "toolName": "bash",
                    "content": [{"type": "text", "text": "12 passed"}],
                    "isError": False,
                    "timestamp": 1767225605000,
                },
            },
        ],
    )
    message = client.last_message("sess-1", cwd="/some/worktree")
    assert message is not None
    parts = message["parts"]
    assert [part["type"] for part in parts] == ["reasoning", "text", "tool"]
    assert parts[0]["reasoning"] == "let me think"
    assert parts[1]["text"] == "running the tests"
    tool = parts[2]
    assert tool["tool"] == "bash"
    assert tool["state"]["status"] == "completed"
    assert tool["state"]["input"] == {"command": "pytest -q"}
    assert tool["state"]["output"] == "12 passed"
    assert tool["state"]["time"]["start"] > 0


def test_last_message_reports_a_running_tool(tmp_path: Path):
    sessions_dir = tmp_path / "sessions"
    client = PiClient(agent_dir=tmp_path / "agent", sessions_dir=sessions_dir)
    write_session(
        sessions_dir,
        "sess-2",
        "/some/worktree",
        [
            message_entry(
                "a1",
                "assistant",
                [{"type": "toolCall", "id": "call-9", "toolName": "bash", "arguments": {"command": "sleep 90"}}],
                "2026-01-01T00:00:01.000Z",
            )
        ],
    )
    message = client.last_message("sess-2", cwd="/some/worktree")
    assert message is not None
    tool = message["parts"][0]
    assert tool["state"]["status"] == "running"
    # The long-tool exemption reads exactly this shape.
    started_ms = tool["state"]["time"]["start"]
    assert started_ms > 0
    age = running_shell_tool_secs(message, time.time())
    assert age is not None and age >= 0


def test_recent_messages_feed_loop_detection(tmp_path: Path):
    sessions_dir = tmp_path / "sessions"
    client = PiClient(agent_dir=tmp_path / "agent", sessions_dir=sessions_dir)
    entries = []
    for index in range(4):
        stamp = f"2026-01-01T00:00:0{index + 1}.000Z"
        entries.append(
            message_entry(
                f"a{index}",
                "assistant",
                [
                    {
                        "type": "toolCall",
                        "id": f"call-{index}",
                        "toolName": "bash",
                        "arguments": {"command": "npm ci"},
                    }
                ],
                stamp,
            )
        )
        entries.append(
            {
                "type": "message",
                "id": f"t{index}",
                "parentId": "",
                "timestamp": stamp,
                "message": {
                    "role": "toolResult",
                    "toolCallId": f"call-{index}",
                    "toolName": "bash",
                    "content": [{"type": "text", "text": "same failure"}],
                    "isError": True,
                    "timestamp": 1767225600000,
                },
            }
        )
    write_session(sessions_dir, "sess-3", "/some/worktree", entries)
    messages = client.recent_messages("sess-3", cwd="/some/worktree", limit=40)
    assert len(messages) == 4
    since = iso_to_epoch("2026-01-01T00:00:00.000Z") or 0.0
    loop = detect_tool_loop(messages, since=since)
    assert loop is not None
    call, count = loop
    assert call == "shell: npm ci"
    assert count == 4


def test_last_message_falls_back_to_the_newest_entry(tmp_path: Path):
    sessions_dir = tmp_path / "sessions"
    client = PiClient(agent_dir=tmp_path / "agent", sessions_dir=sessions_dir)
    write_session(
        sessions_dir,
        "sess-4",
        "/some/worktree",
        [message_entry("u1", "user", [{"type": "text", "text": "hello"}], "2026-01-01T00:00:01.000Z")],
    )
    message = client.last_message("sess-4", cwd="/some/worktree")
    assert message is not None
    assert message["parts"][0]["text"] == "hello"


def test_malformed_lines_are_skipped(tmp_path: Path):
    sessions_dir = tmp_path / "sessions"
    client = PiClient(agent_dir=tmp_path / "agent", sessions_dir=sessions_dir)
    path = write_session(
        sessions_dir,
        "sess-5",
        "/some/worktree",
        [message_entry("a1", "assistant", [{"type": "text", "text": "ok"}], "2026-01-01T00:00:01.000Z")],
    )
    lines = path.read_text(encoding="utf-8").splitlines()
    lines.insert(1, "{not json at all")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    assert len(client.list_sessions(cwd="/some/worktree")) == 1
    message = client.last_message("sess-5", cwd="/some/worktree")
    assert message is not None
    assert len(read_entries(path)) == 2  # header + the one good entry; the corrupt line is skipped


def test_unknown_session_is_none(tmp_path: Path):
    client = PiClient(agent_dir=tmp_path / "agent", sessions_dir=tmp_path / "sessions")
    assert client.last_message("nope", cwd=".") is None
    assert client.recent_messages("nope", cwd=".") == []
    assert client.session_detail("nope", cwd=".") is None
    assert client.last_activity("nope") is None


# ---------------------------------------------------- interrupt, delete, misc


def test_interrupt_reports_file_presence(tmp_path: Path):
    sessions_dir = tmp_path / "sessions"
    client = PiClient(agent_dir=tmp_path / "agent", sessions_dir=sessions_dir)
    write_session(
        sessions_dir,
        "sess-6",
        "/some/worktree",
        [message_entry("a1", "assistant", [{"type": "text", "text": "hi"}], "2026-01-01T00:00:01.000Z")],
    )
    # A session file with no live writer is quiesced: the interrupt succeeds.
    assert client.interrupt_session("sess-6", cwd="/some/worktree") is True
    assert client.interrupt_session("ghost", cwd="/some/worktree") is False


def test_delete_session_removes_the_file(tmp_path: Path):
    sessions_dir = tmp_path / "sessions"
    client = PiClient(agent_dir=tmp_path / "agent", sessions_dir=sessions_dir)
    path = write_session(
        sessions_dir,
        "sess-7",
        "/some/worktree",
        [message_entry("a1", "assistant", [{"type": "text", "text": "hi"}], "2026-01-01T00:00:01.000Z")],
    )
    assert client.delete_session("sess-7", cwd="/some/worktree") is True
    assert not path.exists()
    assert client.delete_session("sess-7", cwd="/some/worktree") is False


def test_last_activity_is_the_newest_disk_signal(tmp_path: Path):
    sessions_dir = tmp_path / "sessions"
    client = PiClient(agent_dir=tmp_path / "agent", sessions_dir=sessions_dir)
    write_session(
        sessions_dir,
        "sess-8",
        "/some/worktree",
        [message_entry("a1", "assistant", [{"type": "text", "text": "hi"}], "2026-01-01T00:00:01.000Z")],
    )
    activity = client.last_activity("sess-8")
    assert activity is not None
    assert activity > 0


def test_running_background_shells_is_empty_and_api_raises(tmp_path: Path):
    client = PiClient(agent_dir=tmp_path / "agent", sessions_dir=tmp_path / "sessions")
    assert client.running_background_shells("any", cwd=".") == []
    with pytest.raises(RuntimeError):
        client.api_get("/api/session", cwd=".")
    with pytest.raises(RuntimeError):
        client.api_post("/api/session/x/interrupt", cwd=".")


def test_list_sessions_with_no_directory_is_empty(tmp_path: Path):
    client = PiClient(agent_dir=tmp_path / "agent", sessions_dir=tmp_path / "missing")
    assert client.list_sessions(cwd=".") == []
    assert client.sessions_in_worktree("/nowhere") == []


def test_session_detail_matches_list_shape(tmp_path: Path):
    sessions_dir = tmp_path / "sessions"
    client = PiClient(agent_dir=tmp_path / "agent", sessions_dir=sessions_dir)
    write_session(
        sessions_dir,
        "sess-9",
        "/some/worktree",
        [message_entry("a1", "assistant", [{"type": "text", "text": "hi"}], "2026-01-01T00:00:01.000Z")],
    )
    detail = client.session_detail("sess-9", cwd="/some/worktree")
    assert detail is not None
    assert detail["id"] == "sess-9"
    assert detail["location"]["directory"] == "/some/worktree"
    assert detail["time"]["updated"] > 0


def test_client_honours_env_agent_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("CURATOR_PI_HOME", str(tmp_path / "env-agent"))
    client = PiClient()
    assert client.agent_dir == tmp_path / "env-agent"
    assert client.sessions_dir == tmp_path / "env-agent" / "sessions"
    monkeypatch.delenv("CURATOR_PI_HOME")


def test_session_detail_aggregates_pi_token_usage(tmp_path: Path):
    sessions_dir = tmp_path / "sessions"
    client = PiClient(agent_dir=tmp_path / "agent", sessions_dir=sessions_dir)
    write_session(
        sessions_dir,
        "sess-tokens",
        "/some/worktree",
        [
            {
                "type": "message",
                "id": "a1",
                "parentId": "",
                "timestamp": "2026-01-01T00:00:01.000Z",
                "message": {
                    "role": "assistant",
                    "content": [{"type": "text", "text": "hi"}],
                    "usage": {"input": 10, "output": 5, "cacheRead": 2, "cacheWrite": 1, "totalTokens": 18},
                },
            },
            {
                "type": "message",
                "id": "u1",
                "parentId": "a1",
                "timestamp": "2026-01-01T00:00:02.000Z",
                "message": {"role": "user", "content": [{"type": "text", "text": "again"}]},
            },
            {
                "type": "message",
                "id": "a2",
                "parentId": "u1",
                "timestamp": "2026-01-01T00:00:03.000Z",
                "message": {
                    "role": "assistant",
                    "content": [{"type": "text", "text": "ok"}],
                    "usage": {
                        "input": 3,
                        "output": 7,
                        "reasoning": 4,
                        "cacheRead": 1,
                        "cacheWrite": 0,
                        "totalTokens": 15,
                    },
                },
            },
        ],
    )
    detail = client.session_detail("sess-tokens", cwd="/some/worktree")
    assert detail is not None
    assert detail["tokens"] == {
        "input": 13,
        "output": 12,
        "reasoning": 4,
        "cache": {"read": 3, "write": 1},
    }
    from curator.pricing import extract_session_tokens

    assert extract_session_tokens(detail) == {
        "input": 13,
        "output": 12,
        "reasoning": 4,
        "cache_read": 3,
        "cache_write": 1,
        "total": 33,
    }


def test_the_whole_session_and_its_size_are_readable(tmp_path: Path):
    client = PiClient(sessions_dir=tmp_path)
    answer = message_entry("a1", "assistant", [{"type": "text", "text": "chose a queue"}], "2026-12-20T10:00:02.000Z")
    answer["message"]["usage"] = {"input": 900, "output": 50, "cacheRead": 9000, "cacheWrite": 0}
    question = message_entry("u1", "user", "please fix it", "2026-12-20T10:00:01.000Z")
    write_session(tmp_path, "ses-1", str(tmp_path), [question, answer])
    rows = client.all_messages("ses-1", cwd=str(tmp_path))
    assert [row["role"] for row in rows] == ["user", "assistant"]
    assert rows[0]["parts"][0]["text"] == "please fix it"
    assert client.session_tokens("ses-1", cwd=str(tmp_path)) == 9950
    summary = {"type": "compaction", "id": "c1", "timestamp": "2026-12-20T10:01:00.000Z", "summary": "so far: a queue"}
    write_session(tmp_path, "ses-2", str(tmp_path), [question, answer, summary])
    assert client.session_tokens("ses-2", cwd=str(tmp_path)) is None
    assert client.all_messages("ses-2", cwd=str(tmp_path))[-1]["summary"] == "so far: a queue"
    assert client.session_tokens("nope", cwd=str(tmp_path)) is None


@pytest.mark.parametrize("works", [True, False])
def test_a_compacted_copy_leaves_the_original_alone(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, works: bool):
    write_session(tmp_path, "ses-1", str(tmp_path), [])
    write_session(tmp_path, "ses-copy", str(tmp_path), [])
    started: list[list[str]] = []
    closed: list[bool] = []

    class Rpc:
        def get_state(self, *, timeout: float) -> dict[str, Any]:
            return {"sessionId": "ses-copy"}

        def compact(self, *, timeout: float) -> dict[str, Any]:
            if not works:
                raise RuntimeError("no model")
            return {}

        def close(self) -> None:
            closed.append(True)

    def start(argv: list[str], *, cwd: str, env: dict[str, str]) -> Rpc:
        started.append(argv)
        return Rpc()

    monkeypatch.setattr("curator.pi_client.start_pi_rpc_process", start)
    client = PiClient(sessions_dir=tmp_path)
    copy = client.compacted_copy("ses-1", "openrouter/some/model", cwd=str(tmp_path))
    assert copy == ("ses-copy" if works else "")
    assert started[0][-2] == "--fork" and closed == [True]
    assert client.find_session_file("ses-1") is not None
    assert (client.find_session_file("ses-copy") is not None) is works


def test_empty_error_retry_entries_do_not_mask_stalls(tmp_path: Path):
    """Repeated empty timeout-error entries must not reset last_message or last_activity."""
    sessions_dir = tmp_path / "sessions"
    client = PiClient(agent_dir=tmp_path / "agent", sessions_dir=sessions_dir)
    user_turn = message_entry("u1", "user", [{"type": "text", "text": "fix the bug"}], "2026-12-27T11:07:52.000Z")
    err1 = {
        "type": "message",
        "id": "err-1",
        "parentId": "u1",
        "timestamp": "2026-12-27T11:12:52.000Z",
        "message": {
            "role": "assistant",
            "content": [],
            "stopReason": "error",
            "errorMessage": "Request timed out.",
        },
    }
    err2 = {
        "type": "message",
        "id": "err-2",
        "parentId": "err-1",
        "timestamp": "2026-12-27T11:17:54.000Z",
        "message": {
            "role": "assistant",
            "content": [],
            "stopReason": "error",
            "errorMessage": "Request timed out.",
        },
    }
    write_session(sessions_dir, "sess-err", "/some/worktree", [user_turn, err1])
    msg1 = client.last_message("sess-err", cwd="/some/worktree")
    act1 = client.last_activity("sess-err")
    assert msg1 is not None and msg1["id"] == "u1"

    write_session(sessions_dir, "sess-err", "/some/worktree", [user_turn, err1, err2])
    msg2 = client.last_message("sess-err", cwd="/some/worktree")
    act2 = client.last_activity("sess-err")
    assert msg2 is not None and msg2["id"] == "u1"
    assert act1 == act2
    assert act2 is not None and act2 < 1798370000.0  # stays at 11:07:52Z, not current mtime


def test_empty_error_after_real_assistant_keeps_real_assistant_message(tmp_path: Path):
    sessions_dir = tmp_path / "sessions"
    client = PiClient(agent_dir=tmp_path / "agent", sessions_dir=sessions_dir)
    real_turn = message_entry("a1", "assistant", [{"type": "text", "text": "checking files"}], "2026-12-27T10:00:00.000Z")
    err_turn = {
        "type": "message",
        "id": "err-timeout",
        "parentId": "a1",
        "timestamp": "2026-12-27T10:05:00.000Z",
        "message": {"role": "assistant", "content": [], "stopReason": "error", "errorMessage": "Request timed out."},
    }
    write_session(sessions_dir, "sess-real", "/some/worktree", [real_turn, err_turn])
    msg = client.last_message("sess-real", cwd="/some/worktree")
    assert msg is not None and msg["id"] == "a1"
    assert msg["parts"][0]["text"] == "checking files"

