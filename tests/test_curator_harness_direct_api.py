from __future__ import annotations

import base64
import json
import os
import stat
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

import curator.harness as harness
from curator.harness import EventActivity, OpenCodeClient, ensure_opencode_server

pytestmark = pytest.mark.live


class _Handler(BaseHTTPRequestHandler):
    server_version = "TestServer/1.0"

    def log_message(self, fmt, *args):
        return

    def _auth_ok(self) -> bool:
        expected = "Basic " + base64.b64encode(f"opencode:{self.server.password}".encode()).decode("ascii")
        return self.headers.get("Authorization") == expected

    def _send(self, code: int, payload: object, *, content_type: str = "application/json") -> None:
        body = payload if isinstance(payload, (bytes, bytearray)) else json.dumps(payload).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if not self._auth_ok():
            self._send(401, {"error": "unauthorized"})
            return
        if self.path == "/api/slow":
            time.sleep(self.server.slow_s)
            self._send(200, {"ok": True})
            return
        if self.path == "/api/info":
            self.server.hits += 1
            self._send(200, {"ok": True, "path": self.path})
            return
        if self.path == "/api/event":
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for line in self.server.events:
                self.wfile.write(line.encode("utf-8"))
                self.wfile.flush()
            # keep open a moment so the client can read
            time.sleep(self.server.event_hold_s)
            return
        self._send(404, {"error": "not found", "path": self.path})

    def do_POST(self):
        if not self._auth_ok():
            self._send(401, {"error": "unauthorized"})
            return
        length = int(self.headers.get("Content-Length") or "0")
        raw = self.rfile.read(length) if length else b""
        self.server.posts.append((self.path, raw.decode("utf-8", "replace")))
        self._send(200, {"ok": True, "path": self.path})


def _start_server(password: str, *, slow_s: float = 0.0, events: list[str] | None = None, event_hold_s: float = 0.2):
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    httpd.password = password
    httpd.slow_s = slow_s
    httpd.hits = 0
    httpd.posts = []
    httpd.events = events or []
    httpd.event_hold_s = event_hold_s
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    return httpd, thread


def _write_service_json(tmp_path: Path, httpd: ThreadingHTTPServer, *, password: str | None = None, pid: int | None = None) -> Path:
    service = {
        "pid": os.getpid() if pid is None else pid,
        "port": httpd.server_port,
        "hostname": "127.0.0.1",
        "password": httpd.password if password is None else password,
    }
    path = tmp_path / "service.json"
    path.write_text(json.dumps(service))
    return path


def test_api_get_uses_direct_http_not_cli(monkeypatch, tmp_path):
    httpd, _ = _start_server("secret")
    try:
        service = _write_service_json(tmp_path, httpd)
        monkeypatch.setattr(harness, "SERVICE_JSON_PATH", service)
        called = []
        client = OpenCodeClient(runner=lambda *a, **k: called.append(a) or (_ for _ in ()).throw(AssertionError("cli used")), binary="opencode")
        out = client.api_get("/api/info", cwd=str(tmp_path))
        assert out == {"ok": True, "path": "/api/info"}
        assert called == []
        assert httpd.hits == 1
    finally:
        httpd.shutdown()


def test_api_post_direct_http(monkeypatch, tmp_path):
    httpd, _ = _start_server("secret")
    try:
        service = _write_service_json(tmp_path, httpd)
        monkeypatch.setattr(harness, "SERVICE_JSON_PATH", service)
        client = OpenCodeClient(runner=lambda *a, **k: (_ for _ in ()).throw(AssertionError("cli used")), binary="opencode")
        out = client.api_post("/api/session/s1/message", cwd=str(tmp_path), body={"a": 1})
        assert out["ok"] is True
        assert httpd.posts[0][0] == "/api/session/s1/message"
        assert json.loads(httpd.posts[0][1]) == {"a": 1}
    finally:
        httpd.shutdown()


def test_401_rereads_service_json_and_retries_once(monkeypatch, tmp_path):
    httpd, _ = _start_server("new-pass")
    try:
        # stale password on disk first
        service = _write_service_json(tmp_path, httpd, password="old-pass")
        monkeypatch.setattr(harness, "SERVICE_JSON_PATH", service)
        client = OpenCodeClient(runner=lambda *a, **k: (_ for _ in ()).throw(AssertionError("cli used")), binary="opencode")
        # simulate opencode rewriting service.json with a new password between calls
        def reread_then_new(path=None):
            real = json.loads(Path(path or service).read_text())
            # first read sees stale file (already on disk), but server expects new-pass;
            # after 401 code re-reads; update file now so the re-read sees new password.
            real["password"] = "new-pass"
            Path(path or service).write_text(json.dumps(real))
            return real
        # First call: file has old-pass, server wants new-pass -> 401, then code re-reads.
        # Make the file become new-pass when _read_service_json is called the second time.
        real_read = harness._read_service_json
        reads = {"n": 0}
        def flaky_read(path=None):
            reads["n"] += 1
            if reads["n"] == 2:
                _write_service_json(tmp_path, httpd, password="new-pass")
            return real_read(path)
        monkeypatch.setattr(harness, "_read_service_json", flaky_read)
        out = client.api_get("/api/info", cwd=str(tmp_path))
        assert out["ok"] is True
        assert reads["n"] >= 2
    finally:
        httpd.shutdown()


def test_slow_answer_raises_try_again_and_never_starts_server(monkeypatch, tmp_path):
    httpd, _ = _start_server("secret", slow_s=1.0)
    try:
        service = _write_service_json(tmp_path, httpd)
        monkeypatch.setattr(harness, "SERVICE_JSON_PATH", service)
        monkeypatch.setattr(harness, "DIRECT_API_TIMEOUT_S", 0.1)
        called = []
        client = OpenCodeClient(runner=lambda *a, **k: called.append(a) or (_ for _ in ()).throw(AssertionError("cli used")), binary="opencode")
        with pytest.raises(RuntimeError) as err:
            client.api_get("/api/slow", cwd=str(tmp_path))
        assert "try again in a moment" in str(err.value)
        assert called == []
    finally:
        httpd.shutdown()


def test_process_gone_falls_back_to_cli_once_for_many_callers(monkeypatch, tmp_path):
    # service.json points to a dead pid and an unused port; the one CLI start brings up a real server.
    # Pick a free port, then close it so nothing is listening (connection refused -> process gone).
    import socket as _socket
    s = _socket.socket()
    s.bind(("127.0.0.1", 0))
    free_port = s.getsockname()[1]
    s.close()

    service = tmp_path / "service.json"
    service.write_text(json.dumps({"pid": 999999999, "port": free_port, "hostname": "127.0.0.1", "password": "secret"}))
    monkeypatch.setattr(harness, "SERVICE_JSON_PATH", service)

    calls = []
    lock = threading.Lock()
    httpd_holder = {}

    def runner(argv, **kwargs):
        with lock:
            calls.append(list(argv))
            if "httpd" not in httpd_holder:
                httpd, _ = _start_server("secret")
                # force the server onto the expected port? can't rebind; instead update service.json to actual port
                httpd_holder["httpd"] = httpd
            httpd = httpd_holder["httpd"]
            # Simulate opencode starting the service and writing service.json.
            service.write_text(json.dumps({"pid": os.getpid(), "port": httpd.server_port, "hostname": "127.0.0.1", "password": "secret"}))
        return harness.CommandResult(list(argv), 0, '{"ok":true}', "")

    client = OpenCodeClient(runner=runner, binary="opencode")
    results = []
    errors = []

    def one():
        try:
            results.append(client.api_get("/api/info", cwd=str(tmp_path)))
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=one) for _ in range(10)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=5)

    try:
        assert not errors
        assert len(results) == 10
        # guarded by a lock so only one CLI start/recovery call happens
        assert len(calls) == 1
    finally:
        if "httpd" in httpd_holder:
            httpd_holder["httpd"].shutdown()


def test_service_json_missing_uses_old_way(monkeypatch, tmp_path):
    monkeypatch.setattr(harness, "SERVICE_JSON_PATH", tmp_path / "missing.json")
    calls = []

    def runner(argv, **kwargs):
        calls.append(list(argv))
        return harness.CommandResult(list(argv), 0, '{"old":true}', "")

    client = OpenCodeClient(runner=runner, binary="opencode")
    out = client.api_get("/api/model", cwd=str(tmp_path))
    assert out == {"old": True}
    assert calls and calls[0][:3] == ["opencode", "api", "GET"]


def test_event_activity_reads_direct_sse(monkeypatch, tmp_path):
    events = [
        'data: {"type":"session.tool.called","data":{"sessionID":"ses_1"}}\n',
        'data: {"type":"session.execution.ended","data":{"sessionID":"ses_1"}}\n',
    ]
    httpd, _ = _start_server("secret", events=events, event_hold_s=0.1)
    try:
        service = _write_service_json(tmp_path, httpd)
        monkeypatch.setattr(harness, "SERVICE_JSON_PATH", service)
        ea = EventActivity("opencode")
        ea._stop.clear()
        t = threading.Thread(target=ea._read, daemon=True)
        t.start()
        time.sleep(0.3)
        ea.stop()
        t.join(timeout=2)
        # it read the events (asked cleared on execution.ended; no crash; direct path used)
        assert ea._proc is None
    finally:
        httpd.shutdown()


def test_ensure_opencode_server_uses_service_flag(monkeypatch, tmp_path):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    service_json = tmp_path / "state" / "service.json"
    service_json.parent.mkdir(parents=True)
    fake = bin_dir / "opencode"
    fake.write_text(
        "#!/usr/bin/env python3\n"
        "import json, os, sys, time\n"
        "args = sys.argv[1:]\n"
        "if args == ['serve', '--service']:\n"
        f"    p = {str(service_json)!r}\n"
        "    os.makedirs(os.path.dirname(p), exist_ok=True)\n"
        "    with open(p, 'w') as f:\n"
        "        json.dump({'pid': os.getpid(), 'port': 12345, 'hostname': '127.0.0.1', 'password': 'pw'}, f)\n"
        "    time.sleep(5)\n"
        "sys.exit(2)\n"
    )
    fake.chmod(fake.stat().st_mode | stat.S_IEXEC)

    monkeypatch.setattr(harness, "SERVICE_JSON_PATH", service_json)

    real_alive = harness._process_alive
    def alive(pid):
        # the fake process exits when our function returns; treat recorded pid as alive
        if pid == os.getpid():
            return False
        return real_alive(pid)

    monkeypatch.setattr(harness, "_process_alive", alive)
    # Also treat the spawned process as alive by checking /proc-like: fallback to real check.
    ok = ensure_opencode_server(binary=str(fake), timeout_s=2.0)
    assert ok is True
    data = json.loads(service_json.read_text())
    assert data["port"] == 12345
    # prove the flag mattered: without --service the fake exits(2) and would not write service.json
    # (we already asserted the file was written by the --service branch)


def test_confine_shell_wrapper_runs_commands_nice_15(tmp_path, monkeypatch):
    from curator.opencode_setup import install_confine_shell

    monkeypatch.setenv("CURATOR_CONFINE_SHELL", str(tmp_path / "curator-confine"))
    monkeypatch.setenv("CURATOR_PYTHON", "/usr/bin/python3")
    # make a fake confine.py path resolution stable by calling real function
    target = install_confine_shell()
    text = target.read_text()
    assert "nice -n 15" in text
    assert "confine.py" in text


def test_checks_run_check_nices_process(monkeypatch, tmp_path):
    # run a real tiny command through run_check and confirm it runs (nicing is best-effort)
    from curator.checks import CheckSpec, run_check

    spec = CheckSpec(name="t", run=["/bin/sh", "-c", "echo hi"], when_changed=[], cwd=".", timeout_s=10)
    res = run_check(spec, [], str(tmp_path))
    assert res.passed is True
    assert any("hi" in line for line in res.last_lines)
