"""Live PI RPC transport: fake JSONL subprocess, delivery, and fallback.

Hermetic: uses a fake `pi` script that speaks RPC JSONL over stdin/stdout.
No real PI, no network, no sockets.
"""

from __future__ import annotations

import contextlib
import json
import os
import stat
import time
from pathlib import Path

import pytest

from curator.notifier import Notifier, NotifierConfig
from curator.pi_client import PiClient
from curator.pi_rpc import PiRpcProcessExited, PiRpcSession, start_pi_rpc_process
from curator.store import Store

NOW = "2026-12-18T00:00:00.000000+00:00"
NOW_EPOCH = 1_800_000_000.0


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
lock = threading.Lock()

def emit(obj):
    sys.stdout.write(json.dumps(obj, separators=(",", ":")) + "\n")
    sys.stdout.flush()

def log_cmd(obj):
    if not cmd_log:
        return
    with open(cmd_log, "a") as f:
        f.write(json.dumps(obj, separators=(",", ":")) + "\n")

def finish_prompt(delay=0.1):
    global streaming
    time.sleep(delay)
    emit({"type":"agent_start"})
    time.sleep(0.05)
    emit({"type":"message_update","assistantMessageEvent":{"type":"text_delta","delta":"hello"}})
    time.sleep(0.05)
    with lock:
        streaming = False
    emit({"type":"agent_end","messages":[]})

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
        emit({"type":"response","id":cid,"command":"get_state","success":True,"data":{"model":{"provider":"openrouter","id":"test-model"},"thinkingLevel":"off","isStreaming":st,"isCompacting":False,"steeringMode":"all","followUpMode":"all","sessionFile":session_file,"sessionId":session_id,"autoCompactionEnabled":True,"messageCount":2,"pendingMessageCount":0}})
    elif typ == "prompt":
        with lock:
            streaming = True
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


def install_fake_pi_rpc(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, session_id: str = "rpc-session-1", script: str = FAKE_PI_RPC):
    sessions_dir = tmp_path / "sessions"
    binary = tmp_path / "fake-pi-rpc"
    binary.write_text(script, encoding="utf-8")
    binary.chmod(binary.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    argv_file = tmp_path / "pi-argv.txt"
    cmd_log = tmp_path / "pi-cmds.jsonl"
    monkeypatch.setenv("PI_TEST_ARGV_FILE", str(argv_file))
    monkeypatch.setenv("PI_TEST_SESSIONS", str(sessions_dir))
    monkeypatch.setenv("PI_TEST_CMD_LOG", str(cmd_log))
    monkeypatch.setenv("PI_TEST_SESSION_ID", session_id)
    return binary, sessions_dir, argv_file, cmd_log


@pytest.fixture()
def store(tmp_path):
    s = Store(tmp_path / "curator.db")
    yield s
    s.close()


def read_cmds(cmd_log: Path) -> list[dict]:
    if not cmd_log.exists():
        return []
    return [json.loads(line) for line in cmd_log.read_text(encoding="utf-8").splitlines() if line.strip()]


def test_rpc_transport_get_state_prompt_and_events(tmp_path, monkeypatch):
    binary, sessions_dir, _argv_file, cmd_log = install_fake_pi_rpc(tmp_path, monkeypatch)
    client = PiClient(binary=str(binary), agent_dir=tmp_path / "agent", sessions_dir=sessions_dir)

    # Start a live run and observe events via log/registry.
    handle = client.run("openrouter/test-model", "do the thing", cwd=str(tmp_path), log_path=str(tmp_path / "run.log"))
    # Wait for the command log to show prompt.
    deadline = time.time() + 10
    while time.time() < deadline:
        cmds = read_cmds(cmd_log)
        if any(c.get("type") == "prompt" for c in cmds):
            break
        time.sleep(0.05)
    cmds = read_cmds(cmd_log)
    assert any(c.get("type") == "get_state" for c in cmds)
    prompt_cmds = [c for c in cmds if c.get("type") == "prompt"]
    assert len(prompt_cmds) == 1
    assert prompt_cmds[0]["message"] == "do the thing"
    # Response ids are present on commands we sent.
    assert prompt_cmds[0].get("id")

    assert handle.wait(timeout=20) == 0
    log = (tmp_path / "run.log").read_text(encoding="utf-8")
    assert "agent_start" in log
    assert "agent_end" in log
    assert "message_update" in log


def test_rpc_session_resume_passes_session_arg_and_supports_get_messages(tmp_path, monkeypatch):
    binary, sessions_dir, argv_file, _cmd_log = install_fake_pi_rpc(tmp_path, monkeypatch, session_id="old-session")
    client = PiClient(binary=str(binary), agent_dir=tmp_path / "agent", sessions_dir=sessions_dir)
    handle = client.run("openrouter/test-model", "continue", cwd=str(tmp_path), session_id="old-session")
    assert handle.wait(timeout=20) == 0
    argv = argv_file.read_text(encoding="utf-8").splitlines()
    assert "--mode" in argv and "rpc" in argv
    assert "--session" in argv
    assert argv[argv.index("--session") + 1] == "old-session"

    # get_messages via live RPC is available through the client's RPC API.
    # Start a fresh live process to query messages.
    rpc = start_pi_rpc_process(
        [str(binary), "--provider", "openrouter", "--model", "test-model", "--mode", "rpc"],
        cwd=str(tmp_path),
        log_path=str(tmp_path / "rpc.log"),
        env={**os.environ},
    )
    try:
        state = rpc.get_state(timeout=10)
        assert state["sessionId"] == "old-session"
        msgs = rpc.get_messages(timeout=10)
        assert isinstance(msgs, list)
        assert any(m.get("role") == "assistant" for m in msgs)
    finally:
        rpc.close()


def test_rpc_abort_and_interrupt(tmp_path, monkeypatch):
    # Fake that stays streaming until abort.
    script = FAKE_PI_RPC.replace(
        """    elif typ == "abort":
        with lock:
            streaming = False
        emit({"type":"response","id":cid,"command":"abort","success":True})""",
        """    elif typ == "abort":
        with lock:
            streaming = False
        emit({"type":"response","id":cid,"command":"abort","success":True})
        emit({"type":"agent_end","messages":[]})""",
    )
    # Make prompt never auto-finish.
    script = script.replace(
        """    elif typ == "prompt":
        with lock:
            streaming = True
        emit({"type":"response","id":cid,"command":"prompt","success":True})
        threading.Thread(target=finish_prompt, daemon=True).start()""",
        """    elif typ == "prompt":
        with lock:
            streaming = True
        emit({"type":"response","id":cid,"command":"prompt","success":True})
        emit({"type":"agent_start"})""",
    )
    binary, sessions_dir, _argv_file, cmd_log = install_fake_pi_rpc(tmp_path, monkeypatch, session_id="live-1", script=script)
    client = PiClient(binary=str(binary), agent_dir=tmp_path / "agent", sessions_dir=sessions_dir)
    handle = client.run("openrouter/test-model", "long task", cwd=str(tmp_path), log_path=str(tmp_path / "run.log"))
    # wait until prompt observed
    deadline = time.time() + 10
    while time.time() < deadline:
        if any(c.get("type") == "prompt" for c in read_cmds(cmd_log)):
            break
        time.sleep(0.05)
    # Interrupt should abort the live rpc session.
    assert client.interrupt_session("live-1", cwd=str(tmp_path)) is True
    # Also abort via rpc handle directly is fine.
    handle.terminate()
    handle.wait(timeout=10)


def test_notifier_delivers_pi_reminder_live_when_rpc_session_exists(store, tmp_path, monkeypatch):
    binary, sessions_dir, _argv_file, cmd_log = install_fake_pi_rpc(tmp_path, monkeypatch, session_id="live-1")
    client = PiClient(binary=str(binary), agent_dir=tmp_path / "agent", sessions_dir=sessions_dir)

    # Start a live RPC process and register it as the session.
    rpc = start_pi_rpc_process(
        [str(binary), "--provider", "openrouter", "--model", "test-model", "--mode", "rpc"],
        cwd=str(tmp_path),
        log_path=str(tmp_path / "rpc.log"),
        env={**os.environ},
    )
    try:
        state = rpc.get_state(timeout=10)
        assert state["sessionId"] == "live-1"
        client._bind_rpc(rpc, session_id="live-1", session_file=state.get("sessionFile"))

        row, _ = store.create_reminder(
            harness="pi", session_id="live-1", text="check the build", due_at=NOW, cwd=str(tmp_path)
        )
        notifier = Notifier(store, {"pi": client}, config=NotifierConfig(poll_s=0))
        counts = notifier.process_reminders_once(NOW_EPOCH)
        assert counts == {"delivered": 1, "queued": 0, "failed": 0}
        delivered = store.get_reminder(row["id"])
        assert delivered["status"] == "delivered"
        cmds = read_cmds(cmd_log)
        # Default queue delivery maps to follow_up on PI RPC.
        assert any(c.get("type") == "follow_up" and c.get("message") == "check the build" for c in cmds)
    finally:
        rpc.close()


def test_notifier_steers_pi_reminder_during_streaming(store, tmp_path, monkeypatch):
    # A fake that stays streaming after prompt until aborted.
    script = FAKE_PI_RPC.replace(
        """    elif typ == "prompt":
        with lock:
            streaming = True
        emit({"type":"response","id":cid,"command":"prompt","success":True})
        threading.Thread(target=finish_prompt, daemon=True).start()""",
        """    elif typ == "prompt":
        with lock:
            streaming = True
        emit({"type":"response","id":cid,"command":"prompt","success":True})
        emit({"type":"agent_start"})""",
    )
    binary, sessions_dir, _argv_file, cmd_log = install_fake_pi_rpc(tmp_path, monkeypatch, session_id="live-2", script=script)
    client = PiClient(binary=str(binary), agent_dir=tmp_path / "agent", sessions_dir=sessions_dir)
    rpc = start_pi_rpc_process(
        [str(binary), "--provider", "openrouter", "--model", "test-model", "--mode", "rpc"],
        cwd=str(tmp_path),
        log_path=str(tmp_path / "rpc.log"),
        env={**os.environ},
    )
    try:
        state = rpc.get_state(timeout=10)
        client._bind_rpc(rpc, session_id="live-2", session_file=state.get("sessionFile"))
        # Make it streaming.
        rpc.prompt("start work", timeout=10)
        deadline = time.time() + 5
        while time.time() < deadline:
            st = rpc.get_state(timeout=5)
            if st.get("isStreaming"):
                break
            time.sleep(0.05)
        assert rpc.get_state(timeout=5).get("isStreaming") is True

        _row, _ = store.create_reminder(
            harness="pi", session_id="live-2", text="urgent steer", due_at=NOW, cwd=str(tmp_path), delivery="steer"
        )
        notifier = Notifier(store, {"pi": client}, config=NotifierConfig(poll_s=0))
        counts = notifier.process_reminders_once(NOW_EPOCH)
        assert counts["delivered"] == 1
        cmds = read_cmds(cmd_log)
        assert any(c.get("type") == "steer" and c.get("message") == "urgent steer" for c in cmds)
    finally:
        with contextlib.suppress(Exception):
            rpc.abort(timeout=5)
        rpc.close()


def test_notifier_queues_pi_when_no_live_session(store):
    # No harness registered => queue (existing behavior preserved).
    row, _ = store.create_reminder(harness="pi", session_id="s", text="later", due_at=NOW)
    notifier = Notifier(store, {}, config=NotifierConfig(poll_s=0))
    counts = notifier.process_reminders_once(NOW_EPOCH)
    assert counts == {"delivered": 0, "queued": 1, "failed": 0}
    assert store.get_reminder(row["id"])["status"] == "queued"


def test_send_synthetic_message_raises_when_no_live_session(tmp_path, monkeypatch):
    binary, sessions_dir, _argv_file, _cmd_log = install_fake_pi_rpc(tmp_path, monkeypatch)
    client = PiClient(binary=str(binary), agent_dir=tmp_path / "agent", sessions_dir=sessions_dir)
    with pytest.raises(RuntimeError, match="no live PI RPC session"):
        client.send_synthetic_message("missing", cwd=str(tmp_path), text="hi", message_id="m1")


def test_rpc_error_response_surfaces(tmp_path, monkeypatch):
    script = FAKE_PI_RPC.replace(
        """    elif typ == "set_steering_mode":
        emit({"type":"response","id":cid,"command":"set_steering_mode","success":True})""",
        """    elif typ == "set_steering_mode":
        emit({"type":"response","id":cid,"command":"set_steering_mode","success":False,"error":"bad mode"})""",
    )
    binary, _sessions_dir, _argv_file, _cmd_log = install_fake_pi_rpc(tmp_path, monkeypatch, script=script)
    rpc = start_pi_rpc_process(
        [str(binary), "--provider", "openrouter", "--model", "test-model", "--mode", "rpc"],
        cwd=str(tmp_path),
        log_path=str(tmp_path / "rpc.log"),
        env={**os.environ},
    )
    try:
        with pytest.raises(Exception, match="bad mode"):
            rpc.set_steering_mode("bogus", timeout=5)
    finally:
        rpc.close()


def test_secret_redaction_in_rpc_stderr(tmp_path, monkeypatch):
    # Fake writes a fake secret to stderr then exits.
    script = r"""#!/usr/bin/env python3
import sys, os, time
sys.stderr.write('token=SUPERSECRET123\n')
sys.stderr.flush()
time.sleep(0.2)
"""
    binary = tmp_path / "fake-pi-rpc"
    binary.write_text(script, encoding="utf-8")
    binary.chmod(binary.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    rpc = start_pi_rpc_process([str(binary)], cwd=str(tmp_path), log_path=str(tmp_path / "rpc.log"), env={**os.environ})
    time.sleep(0.4)
    stderr = rpc.stderr_text()
    assert "SUPERSECRET123" not in stderr
    assert "<redacted>" in stderr.lower() or "redacted" in stderr.lower()
    rpc.close()


@pytest.mark.timeout(20)
def test_an_ended_session_never_waits_for_itself(tmp_path, monkeypatch):
    """Closing before the reader noticed the end, and a command after it, both waited for their own lock forever."""
    # The reader thread is late, so close() is the one that has to write the message.
    monkeypatch.setattr(PiRpcSession, "_on_exit", lambda self: None)
    binary, *_ = install_fake_pi_rpc(tmp_path, monkeypatch)
    rpc = start_pi_rpc_process([str(binary), "--mode", "rpc"], cwd=str(tmp_path), env={**os.environ})
    rpc.close()
    monkeypatch.setattr(PiRpcSession, "is_alive", lambda self: True)
    with pytest.raises(PiRpcProcessExited, match="exited"):
        rpc.send_command({"type": "get_state"}, timeout=1)


def test_error_retry_events_do_not_bump_rpc_last_activity(tmp_path, monkeypatch):
    binary, *_ = install_fake_pi_rpc(tmp_path, monkeypatch)
    rpc = start_pi_rpc_process([str(binary), "--mode", "rpc"], cwd=str(tmp_path), env={**os.environ})
    try:
        rpc._last_activity = 1000.0
        rpc._emit_event({"type": "auto_retry_start", "attempt": 1})
        rpc._emit_event({
            "type": "message_end",
            "message": {"role": "assistant", "content": [], "stopReason": "error", "errorMessage": "Request timed out."},
        })
        rpc._emit_event({"type": "auto_retry_end", "success": False})
        assert rpc.last_activity() == 1000.0

        rpc._emit_event({
            "type": "message_end",
            "message": {"role": "assistant", "content": [{"type": "text", "text": "progress"}], "stopReason": "stop"},
        })
        assert rpc.last_activity() > 1000.0
    finally:
        rpc.close()
